-- Rerank correctness: index scan results must match sequential scan

-- Use higher dimensionality to exercise the full rerank path
-- (low-dim vectors can sometimes bypass rerank entirely)
CREATE TABLE rerank_test (id serial, v vec32(32), payload int DEFAULT 0)
    WITH (fillfactor = 40);

INSERT INTO rerank_test (v)
    SELECT (
        SELECT array_agg(sin(i * 0.1 + j * 0.7)::real)
        FROM generate_series(0, 31) j
    )::vec32(32)
    FROM generate_series(1, 500) i;

-- The query vector, hoisted into an immutable function so the planner folds
-- it to a literal. Read with a subquery it becomes an InitPlan whose own
-- sequential scan lands in every plan and cost below.
SELECT v::text AS rqv FROM rerank_test WHERE id = 42 \gset
SELECT format($f$
    CREATE FUNCTION rqv() RETURNS vec32(32)
        LANGUAGE sql IMMUTABLE PARALLEL SAFE
        AS $b$ SELECT %L::vec32(32) $b$
$f$, :'rqv') \gexec

-- L2 distance
CREATE INDEX idx_rerank_l2 ON rerank_test USING prism (v)
    WITH (centroid_compression = true);

-- Compute ground truth via sequential scan
SET enable_indexscan = off;
CREATE TEMP TABLE truth_l2 AS
    SELECT id, v <-> rqv() AS dist
    FROM rerank_test
    ORDER BY dist LIMIT 10;
RESET enable_indexscan;

-- Compute index scan results (exercises rerank)
-- Small tables, so a sequential scan is the plan the cost model correctly
-- prefers and the scan below is forced through the index. The rows come
-- back either way, so this pins the plan.
SET enable_seqscan = off;
EXPLAIN (COSTS OFF)
    SELECT id FROM rerank_test
    ORDER BY v <-> rqv() LIMIT 10;
CREATE TEMP TABLE result_l2 AS
    SELECT id, v <-> rqv() AS dist
    FROM rerank_test
    ORDER BY v <-> rqv() LIMIT 10;
RESET enable_seqscan;

-- All ground truth top-10 must appear in index results
SELECT count(*) AS matching_ids
    FROM truth_l2 t JOIN result_l2 r USING (id);

-- Distances must match exactly (rerank uses full-precision vectors)
SELECT bool_and(abs(t.dist - r.dist) < 1e-5) AS distances_match
    FROM truth_l2 t JOIN result_l2 r USING (id);

-- Cosine distance
CREATE INDEX idx_rerank_cos ON rerank_test
    USING prism (v vec32_cosine_ops)
    WITH (centroid_compression = true);

SET enable_indexscan = off;
CREATE TEMP TABLE truth_cos AS
    SELECT id, v <=> rqv() AS dist
    FROM rerank_test
    ORDER BY dist LIMIT 10;
RESET enable_indexscan;

SET enable_seqscan = off;
CREATE TEMP TABLE result_cos AS
    SELECT id, v <=> rqv() AS dist
    FROM rerank_test
    ORDER BY v <=> rqv() LIMIT 10;
RESET enable_seqscan;

SELECT count(*) AS matching_ids
    FROM truth_cos t JOIN result_cos r USING (id);

SELECT bool_and(abs(t.dist - r.dist) < 1e-5) AS distances_match
    FROM truth_cos t JOIN result_cos r USING (id);

-- prism.rerank_pool: the plumbing, not the formula.
--
-- At this table size the survivor population is far below any pool the
-- formula produces, so the automatic cap never binds and this cannot pin it
-- (test/unit/test_rerank_pool.c does that). What it does cover is that the
-- GUC reaches the scan at all, that an explicit cap is honoured, and that
-- neither ever truncates below the query's k.

-- Candidates the index reported reranking, read back from EXPLAIN.
--
-- Raises when the counter is absent rather than returning NULL: every
-- comparison against NULL is NULL rather than false, so a probe that stopped
-- finding the field would pass while asserting nothing.
CREATE FUNCTION rerank_candidates(lim int) RETURNS int LANGUAGE plpgsql AS $$
DECLARE
    ej    json;
    cands int;
BEGIN
    EXECUTE format(
        'EXPLAIN (ANALYZE, VERBOSE, COSTS OFF, TIMING OFF, FORMAT JSON)
         SELECT id FROM rerank_test
         ORDER BY v <-> (SELECT v FROM rerank_test WHERE id = 42)
         LIMIT %s', lim)
    INTO ej;
    cands := ((ej->0->'Plan'->'Plans'->1->'Prism')->>'Rerank Candidates')::int;
    IF cands IS NULL THEN
        RAISE EXCEPTION 'Rerank Candidates not found in EXPLAIN output';
    END IF;
    RETURN cands;
END $$;

SET enable_seqscan = off;

-- The automatic pool never reranks fewer than k, or the result set would be
-- truncated.
SET prism.rerank_pool = 0;
SELECT rerank_candidates(10) >= 10 AS auto_pool_at_least_k;

-- An explicit cap is honoured, and still floored at k.
SET prism.rerank_pool = 12;
SELECT rerank_candidates(10) BETWEEN 10 AND 12 AS explicit_cap_honoured;

-- A cap below k must not truncate the result set.
SET prism.rerank_pool = 2;
SELECT count(*) AS rows_at_cap_below_k
    FROM (SELECT id FROM rerank_test
          ORDER BY v <-> (SELECT v FROM rerank_test WHERE id = 42)
          LIMIT 10) s;
RESET prism.rerank_pool;
RESET enable_seqscan;
DROP FUNCTION rerank_candidates(int);

-- HOT pruning redirects the original TIDs retained by the index. Distinct
-- vector radii keep the exact ordering unambiguous, while RaBitQ's estimated
-- ordering must differ so falling back to it cannot pass this check.
DROP INDEX idx_rerank_l2;
DROP INDEX idx_rerank_cos;
TRUNCATE rerank_test;
WITH components AS (
    SELECT i, j, sin(i * 0.37 + j * 0.11) AS x
    FROM generate_series(1, 500) i, generate_series(0, 31) j
), norms AS (
    SELECT i, sqrt(sum(x * x)) AS norm FROM components GROUP BY i
)
INSERT INTO rerank_test (id, v)
    SELECT i, array_agg(((10000 + i) * x / norm)::real ORDER BY j)::vec32
    FROM components JOIN norms USING (i) GROUP BY i ORDER BY i;
CREATE INDEX idx_rerank_hot ON rerank_test USING prism (v)
    WITH (nlist = 1, centroid_fastscan = off, fastscan = off);
CREATE TEMP TABLE hot_roots AS SELECT ctid AS tid FROM rerank_test;

SET enable_indexscan = off;
CREATE TEMP TABLE hot_truth AS
    SELECT array_agg(id) AS ids FROM (
        SELECT id FROM rerank_test
        ORDER BY v <-> array_fill(0::real, ARRAY[32])::vec32 LIMIT 500
    ) q;
RESET enable_indexscan;
SELECT cardinality(ids) = 500 AS all_rows_in_truth FROM hot_truth;

SET enable_seqscan = off;
SET prism.nprobe = 1;
SET prism.rerank_pool = -1;
EXPLAIN (COSTS OFF)
    SELECT id FROM rerank_test
    ORDER BY v <-> array_fill(0::real, ARRAY[32])::vec32 LIMIT 500;
SELECT ids = (SELECT array_agg(id) FROM (
    SELECT id FROM rerank_test
    ORDER BY v <-> array_fill(0::real, ARRAY[32])::vec32 LIMIT 500
) q) AS exact_before_hot FROM hot_truth;
SET prism.rerank = off;
SELECT ids <> (SELECT array_agg(id) FROM (
    SELECT id FROM rerank_test
    ORDER BY v <-> array_fill(0::real, ARRAY[32])::vec32 LIMIT 500
) q) AS estimated_order_differs FROM hot_truth;
RESET prism.rerank;

UPDATE rerank_test SET payload = payload + 1;
VACUUM rerank_test;
CREATE FUNCTION heap_tid_redirected(regclass, tid) RETURNS bool
    AS '$libdir/pgvs_test_helpers', 'vs_test_heap_tid_redirected'
    LANGUAGE C STRICT;
SELECT bool_and(heap_tid_redirected('rerank_test', tid)) AS roots_redirected
    FROM hot_roots;
SELECT ids = (SELECT array_agg(id) FROM (
    SELECT id FROM rerank_test
    ORDER BY v <-> array_fill(0::real, ARRAY[32])::vec32 LIMIT 500
) q) AS exact_after_hot FROM hot_truth;
DROP FUNCTION heap_tid_redirected(regclass, tid);
DROP TABLE hot_roots;
DROP TABLE hot_truth;
RESET enable_seqscan;
RESET prism.nprobe;
RESET prism.rerank_pool;

-- A rerank reads only rows the scan can see. A vector too wide for its heap
-- page lives in TOAST, and a dead row's chunks can be gone before the row
-- itself is: the delete, or the abort of the insert, frees them, a VACUUM of
-- the toast table reclaims them, and the heap tuple stays until its page is
-- pruned. Fetching that tuple's vector would fail on a missing chunk.
CREATE TABLE rerank_toast (id serial, v vec32(1024));
INSERT INTO rerank_toast (v)
    SELECT (
        SELECT array_agg(sin(i * 0.1 + j * 0.7)::real)
        FROM generate_series(0, 1023) j
    )::vec32(1024)
    FROM generate_series(1, 100) i;
CREATE INDEX idx_rerank_toast ON rerank_toast USING prism (v)
    WITH (nlist = 1, centroid_compression = true);

-- Built inside a DO block and in plpgsql, so neither the echo nor the
-- planner's inlining puts a thousand floats into the output; the scan still
-- evaluates it once.
DO $$
BEGIN
    EXECUTE format($f$
        CREATE FUNCTION tqv() RETURNS vec32(1024)
            LANGUAGE plpgsql STABLE PARALLEL SAFE
            AS $b$ BEGIN RETURN %L::vec32(1024); END $b$
    $f$, (SELECT v::text FROM rerank_toast WHERE id = 42));
END $$;

-- The nearest row is deleted, an identical one is inserted and rolled back,
-- and only the toast table is vacuumed: both heap tuples are still there for
-- the index entries to point at, their chunks are not.
DELETE FROM rerank_toast WHERE id = 42;
BEGIN;
INSERT INTO rerank_toast (v) VALUES (tqv());
ROLLBACK;
SELECT reltoastrelid::regclass AS toastrel FROM pg_class
    WHERE oid = 'rerank_toast'::regclass \gset
VACUUM :toastrel;

SET enable_seqscan = off;
EXPLAIN (COSTS OFF)
    SELECT id FROM rerank_toast ORDER BY v <-> tqv() LIMIT 3;
SELECT id FROM rerank_toast ORDER BY v <-> tqv() LIMIT 3;
RESET enable_seqscan;

DROP TABLE rerank_toast;
DROP FUNCTION tqv();

-- A row the scan's snapshot cannot see stays out of the reranked top-k. The
-- executor would drop it anyway, so keeping it costs a visible row its slot.
-- Deleting the five rows nearest the query leaves index entries with the
-- smallest estimates in the candidate set; all ten results must still come
-- back.
CREATE TABLE rerank_invisible (id int, v vec32(8))
    WITH (autovacuum_enabled = false);
INSERT INTO rerank_invisible
    SELECT i, ARRAY[i, sin(i), cos(i), 0, 0, 0, 0, 0]::real[]::vec32
    FROM generate_series(1, 200) i;
CREATE INDEX ON rerank_invisible USING prism (v)
    WITH (nlist = 1, centroid_fastscan = off);
DELETE FROM rerank_invisible WHERE id <= 5;
SET enable_seqscan = off;
SELECT count(*) AS results FROM (
    SELECT id FROM rerank_invisible
    ORDER BY v <-> '[0,0,1,0,0,0,0,0]' LIMIT 10) t;
RESET enable_seqscan;
DROP TABLE rerank_invisible;

-- Ending a rerank releases the buffers that it has read ahead, also when it
-- has not returned all rows. PostgreSQL would warn about one left pinned.
CREATE FUNCTION rerank_some(regclass, int) RETURNS int
    AS '$libdir/pgvs_test_helpers', 'vs_test_rerank_some'
    LANGUAGE C STRICT;
CREATE TABLE rerank_early (v vec32(32)) WITH (autovacuum_enabled = false);
INSERT INTO rerank_early
    SELECT array_fill(i::real, ARRAY[32])::vec32
    FROM generate_series(1, 2000) i;
CREATE INDEX idx_rerank_early ON rerank_early USING prism (v)
    WITH (nlist = 1, centroid_fastscan = off);
SELECT rerank_some('idx_rerank_early', 0) AS none,
       rerank_some('idx_rerank_early', 1) AS one,
       rerank_some('idx_rerank_early', 500) AS some,
       rerank_some('idx_rerank_early', 5000) AS every_row;
DROP TABLE rerank_early;
DROP FUNCTION rerank_some(regclass, int);

-- Cleanup
DROP TABLE rerank_test;

DROP FUNCTION rqv();
