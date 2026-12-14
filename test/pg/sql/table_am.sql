-- An index on a table whose access method is not heap.
--
-- The build reads its training sample through the table access method's
-- ANALYZE support, and takes the row count it sizes the index by from the
-- access method's own estimate. The noblock access method stores rows as
-- heap does, but refuses to build an index from a block range and always
-- estimates the same row count, so a build that reached past the access
-- method would fail or size the index from the table's pages instead.

DO $$ BEGIN PERFORM pg_vectorsearch_version(); END $$;

CREATE FUNCTION noblock_tam_handler(internal)
RETURNS table_am_handler
AS '$libdir/pgvs_test_helpers', 'vs_test_noblock_tam_handler'
LANGUAGE C;
CREATE ACCESS METHOD noblock TYPE TABLE HANDLER noblock_tam_handler;

-- No statistics, so the build has to estimate the row count.
CREATE TABLE noblock_items (id int, v vec32(3)) USING noblock
    WITH (autovacuum_enabled = false);
INSERT INTO noblock_items
SELECT g, ARRAY[g::real, (g % 7)::real, (g % 5)::real]::vec32
FROM generate_series(1, 1000) g;

SET max_parallel_maintenance_workers = 0;
CREATE INDEX noblock_items_v_idx ON noblock_items USING prism (v vec32_l2_ops);

-- The automatic partition count follows the access method's estimate of
-- 100000 rows (a target of 316 partitions, which the tree rounds up), not
-- the 1000 rows the table's pages hold (a target of 31).
SELECT setting::int >= prism_auto_nlist(100000, 3) AS sized_by_estimate,
       source
FROM prism_index_settings('noblock_items_v_idx') WHERE name = 'nlist';

-- Probe every partition, so that the index returns the exact neighbors.
SET prism.nprobe = 1000;
SET enable_seqscan = off;

EXPLAIN (COSTS OFF)
    SELECT id FROM noblock_items ORDER BY v <-> '[3,1,2]' LIMIT 5;
SELECT id, v <-> '[300,1,2]' AS dist
FROM noblock_items ORDER BY v <-> '[300,1,2]' LIMIT 5;

-- Rows inserted after the build are found too.
INSERT INTO noblock_items
SELECT g, ARRAY[g::real, (g % 7)::real, (g % 5)::real]::vec32
FROM generate_series(1001, 1100) g;
SELECT id FROM noblock_items ORDER BY v <-> '[1050,0,0]' LIMIT 3;

-- The same rows in a heap give the same neighbors.
RESET enable_seqscan;
CREATE TABLE noblock_items_heap AS SELECT * FROM noblock_items;
CREATE INDEX noblock_items_heap_v_idx ON noblock_items_heap USING prism (v vec32_l2_ops);
SET enable_seqscan = off;
SELECT count(*) AS differing
FROM (SELECT id FROM noblock_items ORDER BY v <-> '[500,3,3]', id LIMIT 20) a
FULL JOIN (SELECT id FROM noblock_items_heap ORDER BY v <-> '[500,3,3]', id LIMIT 20) b
    USING (id)
WHERE a.id IS NULL OR b.id IS NULL;

-- A partial index samples only the rows its predicate admits.
DROP INDEX noblock_items_v_idx;
CREATE INDEX noblock_items_even_idx ON noblock_items USING prism (v vec32_l2_ops)
    WHERE id % 2 = 0;
SELECT id FROM noblock_items WHERE id % 2 = 0
ORDER BY v <-> '[300,1,2]', id LIMIT 5;
DROP INDEX noblock_items_even_idx;

-- A predicate no row passes leaves the sample empty, and the build falls
-- back to a single partition. The query above cannot tell whether sampling
-- applied the predicate (the posting scan applies it as well); this can.
CREATE INDEX noblock_items_none_idx ON noblock_items USING prism (v vec32_l2_ops)
    WHERE id < 0;
SELECT setting AS nlist FROM prism_index_settings('noblock_items_none_idx')
WHERE name = 'nlist';
DROP INDEX noblock_items_none_idx;

-- A parallel build samples through the participants' scans.
ALTER TABLE noblock_items SET (parallel_workers = 2);
SET max_parallel_maintenance_workers = 2;
CREATE INDEX noblock_items_par_idx ON noblock_items USING prism (v vec32_l2_ops);
SELECT count(*) AS differing
FROM (SELECT id FROM noblock_items ORDER BY v <-> '[500,3,3]', id LIMIT 20) a
FULL JOIN (SELECT id FROM noblock_items_heap ORDER BY v <-> '[500,3,3]', id LIMIT 20) b
    USING (id)
WHERE a.id IS NULL OR b.id IS NULL;

RESET max_parallel_maintenance_workers;
RESET enable_seqscan;
RESET prism.nprobe;
DROP TABLE noblock_items, noblock_items_heap;
DROP ACCESS METHOD noblock;
DROP FUNCTION noblock_tam_handler(internal);
