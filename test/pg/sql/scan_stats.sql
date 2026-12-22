-- Standard PostgreSQL instrumentation of prism scans
--
-- A scan must show up in the same places any index scan does: the
-- cumulative statistics views (pg_statio_*_indexes block hits), and the
-- per-node "Index Searches" counter EXPLAIN ANALYZE reports since
-- PostgreSQL 18. Both are easy to lose: index pages re-pinned through the
-- backend-local buffer-id cache (prism.recent_buffers) bypass ReadBuffer,
-- which is where relation-level hit counting normally happens, and the
-- search counter is the access method's to maintain.

CREATE TABLE scan_stats_test (id serial, v vec32(16));
INSERT INTO scan_stats_test (v)
    SELECT (SELECT array_agg(sin(i * 0.3 + j * 0.9)::real)
            FROM generate_series(0, 15) j)::vec32(16)
    FROM generate_series(1, 400) i;
CREATE INDEX scan_stats_idx ON scan_stats_test USING prism (v)
    WITH (nlist = 8);

SET enable_seqscan = off;
SET prism.nprobe = 8;

-- ============================================================
-- Block hits are attributed to the index
-- ============================================================
-- The first query pins every index page through ReadBuffer and fills the
-- buffer-id cache; from the second query on, warm pages come back through
-- ReadRecentBuffer. The hit count must keep growing across those later
-- queries, or the statistics views under-report a warm index almost
-- completely. Each hit is also a fetch, or pg_statio_*_indexes, which
-- reports fetches minus hits as idx_blks_read, goes negative.
-- pg_stat_force_next_flush makes the pending counts visible without waiting
-- for the flush interval.
SHOW prism.recent_buffers;
SELECT count(*) FROM (SELECT id FROM scan_stats_test
    ORDER BY v <-> '[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' LIMIT 5) t;
SELECT count(*) FROM (SELECT id FROM scan_stats_test
    ORDER BY v <-> '[0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' LIMIT 5) t;
SELECT pg_stat_force_next_flush();
CREATE TEMP TABLE hits_before AS
    SELECT pg_stat_get_blocks_hit('scan_stats_idx'::regclass) AS hits,
           pg_stat_get_blocks_fetched('scan_stats_idx'::regclass) AS fetched;

SELECT count(*) FROM (SELECT id FROM scan_stats_test
    ORDER BY v <-> '[0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0]' LIMIT 5) t;
SELECT pg_stat_force_next_flush();
SELECT pg_stat_get_blocks_hit('scan_stats_idx'::regclass) > hits
    AS warm_index_hits_counted FROM hits_before;
SELECT pg_stat_get_blocks_fetched('scan_stats_idx'::regclass) - fetched >=
       pg_stat_get_blocks_hit('scan_stats_idx'::regclass) - hits
    AS warm_index_hits_are_fetches FROM hits_before;

-- ============================================================
-- Scans and searches
-- ============================================================
-- One search per scan, and one per rescan. Core counts only the tuples a
-- scan returns; the scan count itself (pg_stat_*_indexes.idx_scan) and the
-- per-node "Index Searches" EXPLAIN ANALYZE prints are the access method's
-- to maintain, at the point where its search actually runs.
SELECT pg_stat_force_next_flush();
CREATE TEMP TABLE scans_before AS
    SELECT pg_stat_get_numscans('scan_stats_idx'::regclass) AS scans;
SELECT count(*) FROM (SELECT id FROM scan_stats_test
    ORDER BY v <-> '[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' LIMIT 5) t;
SELECT count(*) FROM generate_series(1, 3) g,
    LATERAL (SELECT id FROM scan_stats_test
        ORDER BY v <-> (SELECT v FROM scan_stats_test WHERE id = g)
        LIMIT 5) s;
SELECT pg_stat_force_next_flush();
SELECT pg_stat_get_numscans('scan_stats_idx'::regclass) - scans
    AS idx_scan_delta_one_plus_three FROM scans_before;

CREATE FUNCTION scan_stats_searches(q text) RETURNS int
    LANGUAGE plpgsql AS $$
DECLARE
    j json;
BEGIN
    EXECUTE 'EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF, '
            'BUFFERS OFF, FORMAT JSON) ' || q INTO j;
    RETURN (jsonb_path_query_first(j::jsonb,
        '$.** ? (@."Node Type" == "Index Scan")."Index Searches"'))::int;
END $$;

SELECT scan_stats_searches($q$
    SELECT id FROM scan_stats_test
    ORDER BY v <-> '[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' LIMIT 5$q$)
    AS searches_single_scan;

SELECT scan_stats_searches($q$
    SELECT s.id FROM generate_series(1, 3) g,
        LATERAL (SELECT id FROM scan_stats_test
            ORDER BY v <-> (SELECT v FROM scan_stats_test WHERE id = g)
            LIMIT 5) s$q$)
    AS searches_three_rescans;

DROP FUNCTION scan_stats_searches(text);

-- ============================================================
-- Inserts do not use the recent-buffers cache
-- ============================================================
-- The cache holds one index per backend and is rebuilt, with a sweep of
-- every shared buffer, on the first cached read of a different index. A
-- statement whose rows land in several indexes -- one partial index per
-- tenant here -- would rebuild it on almost every row, so inserts read
-- without it. Inserts must leave the cache counters untouched, while a
-- query still goes through the cache.
DO $$
DECLARE lib text;
BEGIN
    SELECT probin INTO STRICT lib
        FROM pg_proc WHERE proname = 'prism_handler';
    EXECUTE format('CREATE FUNCTION vs_routing_stats() RETURNS text
        AS %L, ''vs_routing_stats'' LANGUAGE C', lib);
    EXECUTE format('CREATE FUNCTION vs_phase_stats_reset() RETURNS void
        AS %L, ''vs_phase_stats_reset'' LANGUAGE C', lib);
END $$;

CREATE TABLE tenant_insert_test (id serial, tenant int, v vec32(16));
INSERT INTO tenant_insert_test (tenant, v)
    SELECT i % 2, (SELECT array_agg(sin(i * 0.7 + j * 1.3)::real)
                   FROM generate_series(0, 15) j)::vec32(16)
    FROM generate_series(1, 400) i;
CREATE INDEX tenant_insert_t0 ON tenant_insert_test USING prism (v)
    WITH (nlist = 4) WHERE tenant = 0;
CREATE INDEX tenant_insert_t1 ON tenant_insert_test USING prism (v)
    WITH (nlist = 4) WHERE tenant = 1;

SET prism.recent_buffers = on;
SELECT vs_phase_stats_reset();
-- Rows alternate between the two tenants, so each one lands in the other
-- partial index than the row before.
INSERT INTO tenant_insert_test (tenant, v)
    SELECT i % 2, (SELECT array_agg(cos(i * 0.9 + j * 0.4)::real)
                   FROM generate_series(0, 15) j)::vec32(16)
    FROM generate_series(1, 40) i;
SELECT substring(vs_routing_stats() FROM '^bufcache [^|]*') AS after_inserts;

-- The first inserted row of each tenant is found through that tenant's
-- index (row 401 has i = 1, tenant 1; row 402 has i = 2, tenant 0)...
SELECT count(*) AS tenant1_row_found FROM (
    SELECT id FROM tenant_insert_test WHERE tenant = 1
    ORDER BY v <-> (SELECT array_agg(cos(1 * 0.9 + j * 0.4)::real)
                    FROM generate_series(0, 15) j)::vec32(16)
    LIMIT 1) t
WHERE id = 401;
SELECT count(*) AS tenant0_row_found FROM (
    SELECT id FROM tenant_insert_test WHERE tenant = 0
    ORDER BY v <-> (SELECT array_agg(cos(2 * 0.9 + j * 0.4)::real)
                    FROM generate_series(0, 15) j)::vec32(16)
    LIMIT 1) t
WHERE id = 402;
-- ...and those queries did go through the cache: the inserts left every
-- counter at zero, so any nonzero counter now comes from the queries.
SELECT vs_routing_stats() ~ '^bufcache [^|]*(hits|cold|stale)=[1-9]'
    AS queries_use_cache;

RESET prism.recent_buffers;
DROP TABLE tenant_insert_test;
DROP FUNCTION vs_routing_stats();
DROP FUNCTION vs_phase_stats_reset();
RESET prism.nprobe;
RESET enable_seqscan;
DROP TABLE scan_stats_test;
