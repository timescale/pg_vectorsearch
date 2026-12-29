-- prism index access method

-- Create table with vec32 column
CREATE TABLE embeddings (id serial, v vec32(3));

-- Insert deterministic data (grid of vectors)
INSERT INTO embeddings (v)
    SELECT format('[%s,%s,%s]', x * 0.1, y * 0.1, z * 0.1)::vec32
    FROM generate_series(0, 9) x,
         generate_series(0, 9) y,
         generate_series(0, 9) z;

-- Verify data inserted
SELECT count(*) FROM embeddings;

-- L2 with centroid_compression (RaBitQ centroids, supports scan)
CREATE INDEX idx_l2c ON embeddings USING prism (v)
    WITH (centroid_compression = true);

-- Verify index was built (should have pages)
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_l2c';

-- Verify index scan is used for ORDER BY <-> LIMIT
SET enable_seqscan = off;
EXPLAIN (COSTS OFF)
SELECT id, v <-> '[0.5,0.5,0.5]' AS dist
    FROM embeddings ORDER BY v <-> '[0.5,0.5,0.5]' LIMIT 5;

-- ORDER BY distance with LIMIT — should return results via index scan
SELECT count(*) FROM (
    SELECT id, v <-> '[0.5,0.5,0.5]' AS dist
    FROM embeddings ORDER BY v <-> '[0.5,0.5,0.5]' LIMIT 5
) t;
RESET enable_seqscan;

-- Create index with distance_mode relopt
CREATE INDEX idx_sym ON embeddings USING prism (v)
    WITH (distance_mode = 'symmetric', centroid_compression = true);
CREATE INDEX idx_asym ON embeddings USING prism (v)
    WITH (distance_mode = 'asymmetric', centroid_compression = true);

-- GUC: check default, set, and reset
SHOW prism.distance_mode;
SET prism.distance_mode = 'symmetric';
SHOW prism.distance_mode;
SET prism.distance_mode = 'default';
SHOW prism.distance_mode;

-- L2 with uncompressed float centroids — build should work
CREATE INDEX idx_l2_float ON embeddings USING prism (v)
    WITH (centroid_compression = off);
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_l2_float';

-- IP opclass (centroid_compression=auto falls back to float) — build works
CREATE INDEX idx_ip ON embeddings USING prism (v vec32_ip_ops);
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_ip';

-- Cosine opclass with uncompressed float centroids — build should work
CREATE INDEX idx_cos ON embeddings USING prism (v vec32_cosine_ops)
    WITH (centroid_compression = off);
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_cos';

-- Cosine with compression — build should work
CREATE INDEX idx_cosc ON embeddings
    USING prism (v vec32_cosine_ops)
    WITH (centroid_compression = true);
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_cosc';

-- Validation: compression + IP should ERROR
CREATE INDEX idx_bad ON embeddings
    USING prism (v vec32_ip_ops)
    WITH (centroid_compression = true);

-- ============================================================
-- vec16 columns
-- ============================================================
-- The index is the same either way: postings hold RaBitQ codes, and the AM
-- widens a vec16 tuple to float32 on read. What vec16 changes is the
-- heap an exact rerank reads -- at 768d a vec32 row is 3080 bytes and fits
-- 2 to an 8 kB page against vec16's 1544 and 5.
--
-- Every coordinate below is a multiple of 0.1, none of which is exactly
-- representable in f16, so the rows genuinely round on the way in and an
-- exact rerank has to compare against the rounded values rather than the
-- literals.
CREATE TABLE h_embeddings (id serial, v vec16(3));
INSERT INTO h_embeddings (v)
    SELECT format('[%s,%s,%s]', x * 0.1, y * 0.1, z * 0.1)::vec16
    FROM generate_series(0, 9) x,
         generate_series(0, 9) y,
         generate_series(0, 9) z;
ANALYZE h_embeddings;

-- All three vec16 opclasses build.
CREATE INDEX h_idx_l2 ON h_embeddings USING prism (v)
    WITH (centroid_compression = true);
SELECT relpages > 0 AS has_pages FROM pg_class WHERE relname = 'h_idx_l2';
CREATE INDEX h_idx_ip ON h_embeddings USING prism (v vec16_ip_ops);
SELECT relpages > 0 AS has_pages FROM pg_class WHERE relname = 'h_idx_ip';
CREATE INDEX h_idx_cos ON h_embeddings USING prism (v vec16_cosine_ops);
SELECT relpages > 0 AS has_pages FROM pg_class WHERE relname = 'h_idx_cos';

-- The planner picks the index for an ORDER BY over a vec16 query argument.
SET enable_seqscan = off;
EXPLAIN (COSTS OFF)
SELECT id FROM h_embeddings ORDER BY v <-> '[0.5,0.5,0.5]'::vec16 LIMIT 5;
RESET enable_seqscan;

-- Correctness against brute force. Compare the sorted distance sequence
-- rather than ids: the grid is full of exact ties, so which of several
-- equidistant rows comes back is arbitrary while the distances are not.
-- Probing every cluster makes the comparison exact, so a mismatch is a
-- decode or rerank bug and not a recall miss.
SET enable_indexscan = off;
SET enable_bitmapscan = off;
CREATE TEMP TABLE h_exact AS
    SELECT round((v <-> '[0.5,0.5,0.5]'::vec16)::numeric, 6) AS d
        FROM h_embeddings ORDER BY 1 LIMIT 5;
RESET enable_indexscan;
RESET enable_bitmapscan;

SET enable_seqscan = off;
SET prism.nprobe = 1000;
CREATE TEMP TABLE h_idx AS
    SELECT round((v <-> '[0.5,0.5,0.5]'::vec16)::numeric, 6) AS d
        FROM h_embeddings ORDER BY v <-> '[0.5,0.5,0.5]'::vec16 LIMIT 5;
RESET prism.nprobe;
RESET enable_seqscan;

SELECT (SELECT array_agg(d ORDER BY d) FROM h_idx)
     = (SELECT array_agg(d ORDER BY d) FROM h_exact) AS matches_exact,
       (SELECT count(*) FROM h_idx) AS idx_rows;

-- Insert into an indexed vec16 table, then find the new row: its own value
-- must come back at distance 0, which only holds if the insert encoded the
-- widened f16 value and the rerank compared against the same.
INSERT INTO h_embeddings (v) VALUES ('[0.55,0.55,0.55]');
SET enable_seqscan = off;
SET prism.nprobe = 1000;
SELECT round((v <-> '[0.55,0.55,0.55]'::vec16)::numeric, 6) AS inserted_dist
    FROM h_embeddings ORDER BY v <-> '[0.55,0.55,0.55]'::vec16 LIMIT 1;
RESET prism.nprobe;
RESET enable_seqscan;

DROP TABLE h_embeddings;

-- ============================================================
-- Expression indexes are refused
-- ============================================================
-- Rerank reads the indexed value back from the heap via indkey.values[0],
-- which PostgreSQL sets to 0 for an expression index, keeping the expression
-- in indexprs instead. Reading attribute 0 walks off the front of the slot's
-- value array and segfaults the backend in pg_detoast_datum, so the index is
-- refused at build time rather than left to crash at query time.
--
-- Supporting expression indexes means evaluating the index expression over
-- each fetched tuple during rerank, the way the build already evaluates it
-- over each scanned tuple.
--
-- The expression below carries a typmod deliberately. An expression whose
-- result type has none is rejected earlier, by the dimension check, and so
-- never reaches the crashing path -- it would make this test pass for the
-- wrong reason.
CREATE TABLE expr_t (id serial, v vec32(3));
INSERT INTO expr_t (v) VALUES ('[0.1,0.2,0.3]'), ('[0.4,0.5,0.6]');

CREATE INDEX expr_idx ON expr_t
    USING prism ((array_to_vec32(v::real[], 3, false)::vec32(3)));

-- A plain index on the same column is fine: it is the expression, not the
-- column, that is unsupported.
CREATE INDEX plain_idx ON expr_t USING prism (v);
SELECT relpages > 0 AS has_pages FROM pg_class WHERE relname = 'plain_idx';

-- A partial index is also fine -- a predicate changes which rows reach the
-- index, not where the indexed value lives.
CREATE INDEX part_idx ON expr_t USING prism (v) WHERE id > 1;
SELECT relpages > 0 AS has_pages FROM pg_class WHERE relname = 'part_idx';

DROP TABLE expr_t;

-- Insert after index creation (should not crash)
INSERT INTO embeddings (v) VALUES ('[1,1,1]');

-- VACUUM on the index (should not crash)
VACUUM embeddings;

-- Multi-level tree with fan_out (nlist=31, fan_out=4 → 3 levels)
CREATE INDEX idx_ml ON embeddings USING prism (v)
    WITH (fan_out = 4, centroid_compression = true);
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_ml';

-- Multi-level tree scan should return results
SET enable_seqscan = off;
SELECT count(*) FROM (
    SELECT id, v <-> '[0.5,0.5,0.5]' AS dist
    FROM embeddings ORDER BY v <-> '[0.5,0.5,0.5]' LIMIT 5
) t;
RESET enable_seqscan;

-- Multi-level tree with uncompressed float centroids
CREATE INDEX idx_ml_float ON embeddings USING prism (v)
    WITH (fan_out = 4, centroid_compression = off);
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_ml_float';

-- fan_out = 2 (deepest tree)
CREATE INDEX idx_fo2 ON embeddings USING prism (v)
    WITH (fan_out = 2, centroid_compression = true);
SELECT relpages > 0 AS has_pages FROM pg_class
    WHERE relname = 'idx_fo2';

-- Validation: fan_out must be >= 2
CREATE INDEX idx_bad_fo ON embeddings USING prism (v)
    WITH (fan_out = 1);

-- Validation: nlist is bounded at parse time. resolve_build_params clamps
-- an explicit nlist to the same ceiling, so this bound is what keeps the
-- two in agreement rather than the clamp being the only guard.
CREATE INDEX idx_bad_nlist ON embeddings USING prism (v)
    WITH (nlist = 2000001);

-- EXPLAIN ANALYZE: verify prism stats are present with sensible values
SET enable_seqscan = off;
CREATE FUNCTION test_explain_stats() RETURNS TABLE (
    has_clusters bool,
    has_centroid_pages bool,
    has_posting_pages bool,
    has_entries bool,
    has_rerank_cands bool,
    has_results bool,
    has_storage_reads bool
) LANGUAGE plpgsql AS $$
DECLARE
    explain_json json;
    stats json;
BEGIN
    EXECUTE 'EXPLAIN (ANALYZE, VERBOSE, COSTS OFF, FORMAT JSON)
        SELECT id, v <-> ''[0.5,0.5,0.5]'' AS dist
        FROM embeddings ORDER BY v <-> ''[0.5,0.5,0.5]'' LIMIT 5'
    INTO explain_json;
    stats := explain_json->0->'Plan'->'Plans'->0->'Prism';
    RETURN QUERY SELECT
        (stats->>'Posting Lists Scanned')::int > 0,
        (stats->>'Centroid Pages Read')::int > 0,
        (stats->>'Posting Pages Read')::int > 0,
        (stats->>'Posting Entries Scanned')::int > 0,
        (stats->>'Rerank Candidates')::int >= 0,
        (stats->>'Rerank Results')::int > 0,
        (stats->>'Storage Reads')::int > 0;
END $$;
SELECT * FROM test_explain_stats();
DROP FUNCTION test_explain_stats();
RESET enable_seqscan;

-- Cleanup
DROP TABLE embeddings;

-- ============================================================
-- Auto nlist on an unanalyzed TOASTed table
-- ============================================================
-- With no reltuples yet, the partition count is derived from the heap size.
-- Incompressible rows this wide land in TOAST, so the main fork holds only
-- narrow stubs and a width-from-dimension guess undercounts the rows by
-- almost two orders of magnitude, starving the automatic partition count.
-- autovacuum is off so no analyze sneaks in a real reltuples before the
-- build. 2000 rows target ~44 partitions; the band tolerates estimator
-- slack in both directions but not the undercount.
CREATE TABLE hd (id int, v vec32(768)) WITH (autovacuum_enabled = off);
-- external (uncompressed) storage makes the TOASTing deterministic
ALTER TABLE hd ALTER COLUMN v SET STORAGE EXTERNAL;
INSERT INTO hd
    SELECT g, (SELECT ('[' || string_agg((sin(g * 0.7 + j))::text, ',') ||
                       ']')
               FROM generate_series(1, 768) j)::vec32(768)
    FROM generate_series(1, 2000) g;
CREATE INDEX hd_i ON hd USING prism (v);
SELECT count(*) BETWEEN 20 AND 120 AS toast_auto_nlist
  FROM prism_centroid_pages('hd_i') WHERE is_leaf;
DROP TABLE hd;

-- ============================================================
-- Index layout dimension ceiling
-- ============================================================
-- Up to 1968 dimensions a posting list's first page carries the float encode
-- reference beside its entries and any dimension builds. Past that the
-- reference spills onto its own pages and the dimension must suit the fast
-- rotation (a power of two times an odd factor of at most 8), so 1969 and
-- 3000 are rejected up front, as is anything past 8192. 8192 itself builds
-- and answers exactly. The spilled layouts themselves run through the shared
-- cases below.
CREATE TABLE dimcap (id int, v vec32(1969));
CREATE INDEX dimcap_i ON dimcap USING prism (v);
DROP TABLE dimcap;

CREATE TABLE dimcap (v vec32(3000));
CREATE INDEX dimcap_i ON dimcap USING prism (v);
DROP TABLE dimcap;
CREATE TABLE dimcap (v vec32(8193));
CREATE INDEX dimcap_i ON dimcap USING prism (v);
DROP TABLE dimcap;
SELECT rabitq_params_generate(4096, 42);

-- Uncompressed centroids must fit on one page.
CREATE TABLE dimcap (v vec32(4096));
CREATE INDEX dimcap_ip ON dimcap USING prism (v vec32_ip_ops);
CREATE INDEX dimcap_off ON dimcap USING prism (v)
    WITH (centroid_compression = off);
DROP TABLE dimcap;
CREATE TABLE dimcap (v vec16(4096));
CREATE INDEX dimcap_ip ON dimcap USING prism (v vec16_ip_ops);
DROP TABLE dimcap;

CREATE TABLE dimcap (id int, v vec32(8192));
INSERT INTO dimcap
    SELECT g, (SELECT array_agg(sin(g + j)::real)
               FROM generate_series(1, 8192) j)::vec32(8192)
    FROM generate_series(1, 20) g;
CREATE INDEX dimcap_i ON dimcap USING prism (v) WITH (nlist = 4);
-- Fastscan past the inline layout too: each list's code stream starts on the
-- page after its reference chain.
SELECT setting FROM prism_index_settings('dimcap_i') WHERE name = 'fastscan';
SELECT format, count(*) > 0 AS present FROM prism_posting_pages('dimcap_i')
    GROUP BY format ORDER BY format;
-- plpgsql, so the planner keeps the call rather than an InitPlan, whose
-- label differs between PostgreSQL versions.
CREATE FUNCTION dimcap_q(qid int) RETURNS vec32 LANGUAGE plpgsql STABLE AS $$
BEGIN
    RETURN (SELECT v FROM dimcap WHERE id = qid);
END $$;
SET enable_seqscan = off;
EXPLAIN (COSTS OFF) SELECT id FROM dimcap ORDER BY v <-> dimcap_q(7) LIMIT 1;
SELECT id FROM dimcap ORDER BY v <-> dimcap_q(7) LIMIT 1;
-- An insert lands on an AoS page after the fastscan ones.
INSERT INTO dimcap
    SELECT 21, (SELECT array_agg(cos(j)::real)
                FROM generate_series(1, 8192) j)::vec32(8192);
SELECT format, count(*) > 0 AS present FROM prism_posting_pages('dimcap_i')
    GROUP BY format ORDER BY format;
EXPLAIN (COSTS OFF) SELECT id FROM dimcap ORDER BY v <-> dimcap_q(21) LIMIT 1;
SELECT id FROM dimcap ORDER BY v <-> dimcap_q(21) LIMIT 1;
RESET enable_seqscan;
DROP FUNCTION dimcap_q(int);
DROP TABLE dimcap;

-- A spilled AoS list converts to fastscan, and converting it again finds it
-- already done.
CREATE TABLE dimcap (id int, v vec32(4096));
INSERT INTO dimcap
    SELECT g, (SELECT array_agg(sin(g * j)::real)
               FROM generate_series(1, 4096) j)::vec32(4096)
    FROM generate_series(1, 20) g;
CREATE INDEX dimcap_i ON dimcap USING prism (v)
    WITH (nlist = 1, fastscan = off, posting_reference_format = float32);
SELECT format, count(*) > 0 AS present FROM prism_posting_pages('dimcap_i')
    GROUP BY format ORDER BY format;
-- The reference's third page also holds the first 15 entries.
SELECT chain_pos, format, entry_count FROM prism_posting_pages('dimcap_i')
    ORDER BY chain_pos;
CALL prism_convert_posting_to_fastscan('dimcap_i', 0);
SELECT format, count(*) > 0 AS present FROM prism_posting_pages('dimcap_i')
    GROUP BY format ORDER BY format;
CALL prism_convert_posting_to_fastscan('dimcap_i', 0);
CREATE FUNCTION dimcap_q(qid int) RETURNS vec32 LANGUAGE plpgsql STABLE AS $$
BEGIN
    RETURN (SELECT v FROM dimcap WHERE id = qid);
END $$;
SET enable_seqscan = off;
EXPLAIN (COSTS OFF) SELECT id FROM dimcap ORDER BY v <-> dimcap_q(7) LIMIT 1;
SELECT id FROM dimcap ORDER BY v <-> dimcap_q(7) LIMIT 1;
RESET enable_seqscan;
DROP FUNCTION dimcap_q(int);
DROP TABLE dimcap;

-- At the largest dimension a float32 reference stays inline, and a group's
-- codes span more than one page.
CREATE TABLE dimcap (id int, v vec32(1968));
INSERT INTO dimcap
    SELECT g, (SELECT ('[' || string_agg((sin(g + j))::text, ',') || ']')
               FROM generate_series(1, 1968) j)::vec32(1968)
    FROM generate_series(1, 20) g;
CREATE INDEX dimcap_i ON dimcap USING prism (v)
    WITH (nlist = 4, posting_reference_format = float32);
SELECT setting FROM prism_index_settings('dimcap_i') WHERE name = 'fastscan';
CREATE FUNCTION dimcap_q(qid int) RETURNS vec32 LANGUAGE plpgsql STABLE AS $$
BEGIN
    RETURN (SELECT v FROM dimcap WHERE id = qid);
END $$;
SET enable_seqscan = off;
EXPLAIN (COSTS OFF) SELECT id FROM dimcap ORDER BY v <-> dimcap_q(7) LIMIT 1;
SELECT id FROM dimcap ORDER BY v <-> dimcap_q(7) LIMIT 1;
-- An insert lands on an AoS page after the fastscan ones.
INSERT INTO dimcap
    SELECT 21, (SELECT ('[' || string_agg((cos(j))::text, ',') || ']')
                FROM generate_series(1, 1968) j)::vec32(1968);
EXPLAIN (COSTS OFF) SELECT id FROM dimcap ORDER BY v <-> dimcap_q(21) LIMIT 1;
SELECT id FROM dimcap ORDER BY v <-> dimcap_q(21) LIMIT 1;
RESET enable_seqscan;
DROP FUNCTION dimcap_q(int);
DROP TABLE dimcap;

-- ============================================================
-- RaBitQ rotation-matrix cache liveness across differently-dimensioned scans
-- ============================================================
-- The per-backend cache that holds the (expensive to build) RaBitQ
-- rotation matrix is keyed by (dim, seed). A scan checks the matrix out
-- at beginscan and holds a direct reference to it (prism_rescan never
-- re-derives it), so the cache must never free an entry that a
-- still-open scan is holding, no matter how many other dimensions get
-- checked out and evicted around it.
--
-- idx_a is dimension 8. idx_c is dimension 256 -- a different (dim, seed)
-- cache key. A single query's target list runs a correlated subquery
-- against each, once per outer row of "probes": PostgreSQL reuses
-- (rescans) the same inner scan node across outer rows rather than
-- starting a fresh scan each time, so row 2's evaluation of idx_a's
-- subquery rescans the exact same scan idx_a's row-1 evaluation opened,
-- with whatever matrix pointer that scan cached back then -- after row
-- 1's idx_c subquery evaluation has already checked out (and, if the
-- cache does not keep it alive, evicted) a dimension-256 entry in
-- between. If the dimension-8 entry was freed instead of kept alive,
-- idx_a's row-2 result reads freed memory and returns a wrong nearest
-- neighbor.
SET enable_seqscan = off;

CREATE TABLE cache_a (id int, v vec32(8));
INSERT INTO cache_a
    SELECT g, format('[%s,0,0,0,0,0,0,0]', g)::vec32
    FROM generate_series(1, 2000) g;
CREATE INDEX idx_a ON cache_a USING prism (v) WITH (nlist = 64);

CREATE TABLE cache_c (id int, v vec32(256));
INSERT INTO cache_c
    SELECT g, ('[' || g::text || repeat(',0', 255) || ']')::vec32
    FROM generate_series(1, 2000) g;
CREATE INDEX idx_c ON cache_c USING prism (v) WITH (nlist = 64);

-- Non-integer query points avoid distance ties, so each nearest-1 answer
-- is unambiguous: row 1 probes near 1500, row 2 probes near 1600.
CREATE TABLE probes (rown int, qa vec32(8), qc vec32(256));
INSERT INTO probes VALUES
    (1, '[1500.3,0,0,0,0,0,0,0]',
        ('[' || '1500.6' || repeat(',0', 255) || ']')::vec32),
    (2, '[1600.3,0,0,0,0,0,0,0]',
        ('[' || '1600.6' || repeat(',0', 255) || ']')::vec32);

-- Both subqueries must return their query point's exact nearest integer
-- on every row, including row 2 -- the row whose idx_a evaluation
-- rescans a scan that idx_c's row-1 evaluation may have invalidated in
-- between.
SELECT
    rown,
    (SELECT id FROM cache_a ORDER BY v <-> qa LIMIT 1) AS nearest_a,
    (SELECT id FROM cache_c ORDER BY v <-> qc LIMIT 1) AS nearest_c
FROM probes ORDER BY rown;

RESET enable_seqscan;
DROP TABLE probes;
DROP TABLE cache_a;
DROP TABLE cache_c;

-- ============================================================
-- Per-backend RaBitQ params cache: refcounting, decay, eviction
-- ============================================================
-- Include test helpers for introspecting the cache. The helper file
-- silences its own definitions and docs (see sql/test_helpers.sql), so
-- they don't land in this test's expected output.
\getenv abs_srcdir PG_ABS_SRCDIR
\set helper_sql :abs_srcdir '/sql/test_helpers.sql'
\i :helper_sql

-- The cache is per-backend state and the exact usage arithmetic below
-- counts every checkout from zero, so start from an empty cache,
-- independent of whatever the sections above checked out. (The count
-- dropped here depends on those sections, so only assert the reset.)
SELECT rabitq_cache_clear() >= 0 AS cleared;

-- Checkouts happen at query time (a scan's first fetch) and at index
-- tuple insertion; index BUILDS generate their rotation matrix
-- privately and never touch this cache -- the setup below creates all
-- ten indexes first and the stats stay empty until the first query.
SET enable_seqscan = off;

-- Ten tiny tables+indexes, dims 8..80. Rows are inserted before each
-- index exists, so nothing here checks a matrix out.
DO $$
DECLARE d int;
BEGIN
    FOREACH d IN ARRAY ARRAY[8, 16, 24, 32, 40, 48, 56, 64, 72, 80] LOOP
        EXECUTE format('CREATE TABLE cache_t%s (id int, v vec32(%s))',
                       d, d);
        EXECUTE format($i$INSERT INTO cache_t%s
            SELECT g, ('[' || g::text || repeat(',0', %s - 1) || ']')::vec32
            FROM generate_series(1, 256) g$i$, d, d);
        EXECUTE format('CREATE INDEX cache_i%s ON cache_t%s '
                       'USING prism (v) WITH (nlist = 4)', d, d);
    END LOOP;
END $$;

SELECT dim, refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() ORDER BY dim;

-- Fill the cache to its soft target (8 entries) with a distinct usage
-- score per entry — the first checkout of a dimension enters at 1.0,
-- every further checkout adds 1.0 — so each eviction below has exactly
-- one possible victim. dim 8 is queried once: the unique minimum.
DO $$
DECLARE d int; i int; r int;
BEGIN
    FOREACH d IN ARRAY ARRAY[8, 16, 24, 32, 40, 48, 56, 64] LOOP
        FOR i IN 1 .. d / 8 LOOP
            EXECUTE format(
                'SELECT id FROM cache_t%s ORDER BY v <-> %L LIMIT 1',
                d, '[1' || repeat(',0', d - 1) || ']') INTO r;
        END LOOP;
    END LOOP;
END $$;

SELECT dim, refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() ORDER BY dim;

-- A miss with the cache at its target — the first dim-72 query — decays
-- every usage score by 0.99 and evicts the least-used idle entry: dim 8.
SELECT id FROM cache_t72
ORDER BY v <-> ('[1' || repeat(',0', 71) || ']')::vec32 LIMIT 1;

SELECT dim, refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() ORDER BY dim;

-- Refcounting: a scan checks its entry out at its first fetch (scan
-- setup is lazy — DECLARE alone holds nothing) and checks it back in
-- when the scan closes. Two concurrent scans of the same-dimension
-- index hold two checkouts.
BEGIN;
DECLARE c16a CURSOR FOR
    SELECT id FROM cache_t16 ORDER BY v <-> ('[1' || repeat(',0', 15) || ']')::vec32 LIMIT 5;
DECLARE c16b CURSOR FOR
    SELECT id FROM cache_t16 ORDER BY v <-> ('[2' || repeat(',0', 15) || ']')::vec32 LIMIT 5;
SELECT refcount FROM rabitq_params_cache() WHERE dim = 16;
FETCH 1 FROM c16a;
SELECT refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() WHERE dim = 16;
FETCH 1 FROM c16b;
SELECT refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() WHERE dim = 16;
CLOSE c16a;
SELECT refcount FROM rabitq_params_cache() WHERE dim = 16;
CLOSE c16b;
SELECT refcount FROM rabitq_params_cache() WHERE dim = 16;
COMMIT;

-- Held-entry immunity: check dim 72 out (usage 2.0 — the strict global
-- minimum: every idle entry is >= 2.9403 by now) and, while holding it,
-- force another miss with the first dim-80 query. The sweep must skip
-- the held global minimum and evict the least-used idle entry instead:
-- dim 24.
BEGIN;
DECLARE c72 CURSOR FOR
    SELECT id FROM cache_t72 ORDER BY v <-> ('[1' || repeat(',0', 71) || ']')::vec32 LIMIT 5;
FETCH 1 FROM c72;
SELECT refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() WHERE dim = 72;

SELECT id FROM cache_t80
ORDER BY v <-> ('[1' || repeat(',0', 79) || ']')::vec32 LIMIT 1;

-- dim 24 gone; dim 72 survived its own global-minimum usage because it
-- was held. Everything else decayed by another factor of 0.99.
SELECT dim, refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() ORDER BY dim;
COMMIT;

-- The commit closed the held scan: checkout released.
SELECT refcount FROM rabitq_params_cache() WHERE dim = 72;

-- ============================================================
-- Error safety: checkouts must be returned on every error path
-- ============================================================
-- Checkouts are registered with the checkout-time resource owner, so a
-- scan or insert that never reaches its normal release still returns
-- its refcount when the owner is released. Without that, one aborted
-- query would pin its entry unevictable for the backend's lifetime.

-- Abort with an open cursor (the portal is dropped without endscan).
-- Expected: refcount 1 while the cursor is open, back to 0 after
-- ROLLBACK; usage keeps its checkout bump.
BEGIN;
DECLARE cabort CURSOR FOR
    SELECT id FROM cache_t80 ORDER BY v <-> ('[1' || repeat(',0', 79) || ']')::vec32 LIMIT 5;
FETCH 1 FROM cabort;
SELECT refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() WHERE dim = 80;
SELECT 1 / 0;
ROLLBACK;
SELECT refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() WHERE dim = 80;

-- Savepoint scoping: two cursors, the inner one opened inside a
-- savepoint that is rolled back. Expected: refcount 1 (outer) -> 2
-- (inner) -> 1 after ROLLBACK TO with the outer cursor still
-- fetchable -> 0 after COMMIT.
BEGIN;
DECLARE couter CURSOR FOR
    SELECT id FROM cache_t72 ORDER BY v <-> ('[1' || repeat(',0', 71) || ']')::vec32 LIMIT 5;
FETCH 1 FROM couter;
SELECT refcount FROM rabitq_params_cache() WHERE dim = 72;
SAVEPOINT s1;
DECLARE cinner CURSOR FOR
    SELECT id FROM cache_t72 ORDER BY v <-> ('[2' || repeat(',0', 71) || ']')::vec32 LIMIT 5;
FETCH 1 FROM cinner;
SELECT refcount FROM rabitq_params_cache() WHERE dim = 72;
ROLLBACK TO s1;
SELECT refcount FROM rabitq_params_cache() WHERE dim = 72;
FETCH 1 FROM couter;
COMMIT;
SELECT refcount FROM rabitq_params_cache() WHERE dim = 72;

-- Insert path: each inserted tuple checks the matrix out and releases
-- it. Expected: usage up by exactly 1.0, refcount back at 0.
INSERT INTO cache_t80
    SELECT 999, ('[9' || repeat(',0', 79) || ']')::vec32;
SELECT refcount, round(usage::numeric, 4) AS usage
FROM rabitq_params_cache() WHERE dim = 80;

-- The rotated global mean must outlive a relcache invalidation during an
-- insert. Reading an out-of-line value opens its TOAST relation, and taking
-- that lock can process an invalidation that frees the index's cached copy;
-- routing with freed memory found no leaf ("no leaf partition found for an
-- insert into index"). debug_discard_caches = 1 resets the caches at every
-- such point, which makes this deterministic on builds that support it
-- (standard assertion-enabled builds); elsewhere it only checks the path.
SELECT max_val::int > 0 AS discard_caches FROM pg_settings
    WHERE name = 'debug_discard_caches' \gset
CREATE TABLE inval_tgt (id int PRIMARY KEY, v vec16(1024));
ALTER TABLE inval_tgt ALTER COLUMN v SET STORAGE PLAIN;
INSERT INTO inval_tgt
SELECT g, (SELECT array_agg(sin(g * 0.37 + d)) FROM generate_series(1, 1024) d)::vec16(1024)
FROM generate_series(1, 2000) g;
-- Centroid compression is what routes with the mean, so pin it on.
CREATE INDEX inval_tgt_ix ON inval_tgt USING prism (v vec16_cosine_ops)
    WITH (centroid_compression = on);
CREATE TABLE inval_src (id int, v vec16(1024));
ALTER TABLE inval_src ALTER COLUMN v SET STORAGE EXTERNAL;
INSERT INTO inval_src
SELECT 10000 + g, (SELECT array_agg(cos(g * 0.53 + d)) FROM generate_series(1, 1024) d)::vec16(1024)
FROM generate_series(1, 20) g;
-- The source really is out of line, so the insert below reads TOAST.
SELECT pg_relation_size(reltoastrelid) > 0 AS source_toasted
    FROM pg_class WHERE oid = 'inval_src'::regclass;
\if :discard_caches
SET debug_discard_caches = 1;
\endif
INSERT INTO inval_tgt SELECT id, v FROM inval_src;
\if :discard_caches
RESET debug_discard_caches;
\endif
-- Every new row is in the index.
SELECT count(DISTINCT tid) AS indexed_new_rows
FROM prism_tids_clusters(
    'inval_tgt_ix', (SELECT array_agg(ctid) FROM inval_tgt WHERE id > 10000));
DROP TABLE inval_tgt, inval_src;

-- A metapage flag this binary does not know means a newer version wrote the
-- index, possibly in a layout this one would misread. Every entry point
-- refuses it: scans and maintenance through the relcache entry, and the
-- inspection functions and fastscan conversion, which read the metapage
-- themselves. Clearing the flag makes the index usable again. The lists are
-- AoS, so a conversion that got through would show as a fastscan list.
CREATE TABLE flagtest (id int, v vec32(3));
INSERT INTO flagtest
    SELECT i, ARRAY[i, i + 1, i + 2]::real[]::vec32(3)
    FROM generate_series(1, 50) i;
CREATE INDEX flagtest_idx ON flagtest USING prism (v)
    WITH (nlist = 1, fastscan = off);
SELECT set_meta_flags('flagtest_idx', meta_flags('flagtest_idx') | 128);
SELECT id FROM flagtest ORDER BY v <-> '[1,2,3]'::vec32 LIMIT 1;
SELECT count(*) FROM prism_index_settings('flagtest_idx');
SELECT count(*) FROM prism_centroid_pages('flagtest_idx');
SELECT count(*) FROM prism_posting_pages('flagtest_idx');
SELECT count(*) FROM prism_tids_clusters('flagtest_idx', ARRAY['(0,1)']::tid[]);
CALL prism_convert_posting_to_fastscan('flagtest_idx', 0);
CALL prism_rebalance('flagtest_idx');
SELECT set_meta_flags('flagtest_idx', meta_flags('flagtest_idx') & ~128);
SELECT bool_and(format = 'aos') AS not_converted
    FROM prism_posting_pages('flagtest_idx');
SELECT id FROM flagtest ORDER BY v <-> '[1,2,3]'::vec32 LIMIT 1;
DROP TABLE flagtest;

-- Cleanup.
DO $$
DECLARE d int;
BEGIN
    FOREACH d IN ARRAY ARRAY[8, 16, 24, 32, 40, 48, 56, 64, 72, 80] LOOP
        EXECUTE format('DROP TABLE IF EXISTS cache_t%s', d);
    END LOOP;
END $$;

DROP FUNCTION rabitq_params_cache();
DROP FUNCTION rabitq_cache_clear();
DROP FUNCTION append_centroid_page(regclass);
DROP FUNCTION meta_magic(regclass);
DROP FUNCTION meta_flags(regclass);
DROP FUNCTION set_meta_flags(regclass, integer);
RESET enable_seqscan;

-- The same lifecycle checks cover inline and spilled references, with the
-- default float16 ones. At 768 and 3072 dimensions a list's reference is
-- inline. At 4096 it spills onto two pages, and the second also holds the
-- list's first entries, so one holds only reference. The float32 layout has
-- a test of its own (posting_reference_float32).
SET maintenance_work_mem = '512MB';
\i :helper_sql
\set cases_sql :abs_srcdir '/sql/index_cases.sql'
\set expected_magic 50524907
\set dim 768
\set reference_pages 0
\set mean_pages 0
\set spilled false
\i :cases_sql
\set dim 3072
\set mean_pages 2
\i :cases_sql
\set dim 4096
\set reference_pages 1
\set mean_pages 3
\set spilled true
\i :cases_sql

-- An index built with no options at all gets the default.
CREATE TABLE ref16_plain (v vec32(3));
CREATE INDEX ref16_plain_idx ON ref16_plain USING prism (v);
SELECT setting, source FROM prism_index_settings('ref16_plain_idx')
    WHERE name = 'posting_reference_format';
DROP TABLE ref16_plain;

-- A reference float16 cannot hold is refused when the index is built,
-- where float32 holds it. posting_reference_format takes only the two types.
CREATE TABLE ref16_big (id int, v vec32(3));
INSERT INTO ref16_big VALUES (1, '[1e6,1e6,1e6]'), (2, '[2e6,2e6,2e6]');
CREATE INDEX ref16_big_idx ON ref16_big USING prism (v) WITH (nlist = 1);
CREATE INDEX ref16_big_idx ON ref16_big USING prism (v)
    WITH (nlist = 1, posting_reference_format = float32);
SELECT setting, source FROM prism_index_settings('ref16_big_idx')
    WHERE name = 'posting_reference_format';
DROP INDEX ref16_big_idx;
CREATE INDEX ref16_big_idx ON ref16_big USING prism (v)
    WITH (nlist = 1, posting_reference_format = float64);
DROP TABLE ref16_big;

-- Converting a list with a float16 reference to fastscan keeps the
-- reference, so a query finds the same rows before and after.
CREATE TABLE ref16_conv (id int, v vec32(768));
INSERT INTO ref16_conv
    SELECT g, (SELECT array_agg(sin(g * 0.37 + j * 0.11)::real)
               FROM generate_series(0, 767) j)::vec32
    FROM generate_series(1, 300) g;
CREATE INDEX ref16_conv_idx ON ref16_conv USING prism (v)
    WITH (nlist = 2, fastscan = off, posting_reference_format = float16);
SET enable_seqscan = off;
CREATE TEMP TABLE ref16_before AS
    SELECT id FROM ref16_conv
    ORDER BY v <-> (SELECT v FROM ref16_conv WHERE id = 7) LIMIT 10;
SET client_min_messages = warning;
CALL prism_convert_posting_to_fastscan('ref16_conv_idx', 0);
CALL prism_convert_posting_to_fastscan('ref16_conv_idx', 1);
RESET client_min_messages;
SELECT bool_and(format = 'fastscan') AS all_converted
    FROM prism_posting_pages('ref16_conv_idx') WHERE is_first;
SELECT count(*) AS same_rows FROM ref16_before
    WHERE id IN (SELECT id FROM ref16_conv
                 ORDER BY v <-> (SELECT v FROM ref16_conv WHERE id = 7)
                 LIMIT 10);
RESET enable_seqscan;
DROP TABLE ref16_before;
DROP TABLE ref16_conv;

-- A NULL query vector has no distance to any row, so any rows answer the
-- query and their distances are NULL. A generic plan keeps the argument a
-- parameter, so the plan shows the index scan. The unit vector the scan
-- searches with for NULL, and a zero vector, are ordinary queries when the
-- user supplies them. Their distances are real, except that a zero vector
-- has no cosine distance, which is NaN.
CREATE TABLE nullq (id serial, v vec32(8));
INSERT INTO nullq (v)
    SELECT (SELECT array_agg(sin(i * 0.1 + j * 0.7)::real)
            FROM generate_series(0, 7) j)::vec32
    FROM generate_series(1, 500) i;
SET enable_seqscan = off;
SET plan_cache_mode = force_generic_plan;
-- Probing every list and reranking every row makes the real distances exact.
SET prism.nprobe = 64;
SET prism.rerank_pool = 500;
\pset null NULL
PREPARE nullq_l2(vec32) AS
    SELECT id BETWEEN 1 AND 500 AS stored_row,
           round((v <-> $1)::numeric, 4) AS distance
    FROM nullq ORDER BY v <-> $1 LIMIT 3;
PREPARE nullq_ip(vec32) AS
    SELECT id BETWEEN 1 AND 500 AS stored_row,
           round((v <#> $1)::numeric, 4) AS distance
    FROM nullq ORDER BY v <#> $1 LIMIT 3;
PREPARE nullq_cos(vec32) AS
    SELECT id BETWEEN 1 AND 500 AS stored_row,
           round((v <=> $1)::numeric, 4) AS distance
    FROM nullq ORDER BY v <=> $1 LIMIT 3;

CREATE INDEX nullq_idx ON nullq USING prism (v);
SELECT DISTINCT format FROM prism_posting_pages('nullq_idx');
EXPLAIN (COSTS OFF) EXECUTE nullq_l2(NULL);
EXECUTE nullq_l2(NULL);
EXECUTE nullq_l2('[1,0,0,0,0,0,0,0]');
EXECUTE nullq_l2('[0,0,0,0,0,0,0,0]');
-- A rescan switches between NULL and a real vector, which still finds
-- itself.
SELECT q.k, count(*) AS rows, count(s.distance) AS real_distances,
       bool_or(s.id = 42) AS found_itself
FROM (VALUES (1, NULL), (2, (SELECT v FROM nullq WHERE id = 42)), (3, NULL))
         q(k, v),
     LATERAL (SELECT id, t.v <-> q.v AS distance FROM nullq t
              ORDER BY t.v <-> q.v LIMIT 3) s
GROUP BY q.k ORDER BY q.k;
DROP INDEX nullq_idx;

CREATE INDEX nullq_idx ON nullq USING prism (v vec32_ip_ops)
    WITH (fastscan = off);
SELECT DISTINCT format FROM prism_posting_pages('nullq_idx');
EXPLAIN (COSTS OFF) EXECUTE nullq_ip(NULL);
EXECUTE nullq_ip(NULL);
EXECUTE nullq_ip('[1,0,0,0,0,0,0,0]');
EXECUTE nullq_ip('[0,0,0,0,0,0,0,0]');
DROP INDEX nullq_idx;

CREATE INDEX nullq_idx ON nullq USING prism (v vec32_cosine_ops);
EXPLAIN (COSTS OFF) EXECUTE nullq_cos(NULL);
EXECUTE nullq_cos(NULL);
EXECUTE nullq_cos('[1,0,0,0,0,0,0,0]');
EXECUTE nullq_cos('[0,0,0,0,0,0,0,0]');
-- A subquery that matches no row is NULL too.
SELECT id BETWEEN 1 AND 500 AS stored_row,
       v <=> (SELECT v FROM nullq WHERE id = -1) AS distance
FROM nullq ORDER BY v <=> (SELECT v FROM nullq WHERE id = -1) LIMIT 3;

\pset null ''
DEALLOCATE nullq_l2;
DEALLOCATE nullq_ip;
DEALLOCATE nullq_cos;
RESET prism.nprobe;
RESET prism.rerank_pool;
RESET plan_cache_mode;
RESET enable_seqscan;
DROP TABLE nullq;

DROP FUNCTION rabitq_params_cache();
DROP FUNCTION rabitq_cache_clear();
DROP FUNCTION append_centroid_page(regclass);
DROP FUNCTION meta_magic(regclass);
DROP FUNCTION meta_flags(regclass);
DROP FUNCTION set_meta_flags(regclass, integer);
RESET maintenance_work_mem;
