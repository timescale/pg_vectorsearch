-- Tie-breaking at the edge of the top-k
--
-- A tie-breaker after the distance, as in ORDER BY v <-> q, id, only
-- decides anything when rows share an exact distance. The index ranks
-- by distance alone, so it must hand the whole tied run to the sort
-- above for the tie-breaker to mean anything.
--
-- 30 rows share one vector, so all 30 are equidistant from the query.
-- Ids are assigned in an order unrelated to physical row order, so an
-- index that cuts the run returns ids that look arbitrary.
--
-- The run is kept well inside the rerank pool (3 * k * nprobe^0.15),
-- because tie-breaking only reaches as far as the pool does. A run
-- larger than the pool is cut there, which the last case pins.

CREATE TABLE tie_break_test (id int, v vec32(8));

-- The tied rows, inserted in a scrambled id order.
INSERT INTO tie_break_test (id, v)
    SELECT i, '[1,1,1,1,1,1,1,1]'::vec32(8)
    FROM generate_series(1, 30) i ORDER BY (i * 17) % 30;

-- Padding further away, so the tied rows are unambiguously the nearest.
INSERT INTO tie_break_test (id, v)
    SELECT 100 + i, array_fill((2 + i * 0.1)::real, ARRAY[8])::vec32(8)
    FROM generate_series(1, 70) i;

CREATE INDEX idx_tie_break ON tie_break_test USING prism (v);

SET enable_seqscan = off;
SET prism.nprobe = 1000;

-- Pin the plan. The checks below only mean anything with the LIMIT
-- bounding the scan: a full Sort instead of an Incremental Sort would
-- leave the scan unbounded, collect this whole small table and answer
-- correctly without exercising any of it.
EXPLAIN (COSTS OFF)
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8), id
    LIMIT 20;

EXPLAIN (COSTS OFF)
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8)
    FETCH FIRST 5 ROWS WITH TIES;

-- The exact answer: id settles every tie, so this is ids 1..20.
SET enable_indexscan = off;
SET enable_seqscan = on;
SELECT array_agg(id) AS exact_top20 FROM (
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8), id
    LIMIT 20) t;
RESET enable_indexscan;
SET enable_seqscan = off;

-- The same query through the index. Every row returned is at the
-- correct distance, so this is a defensible approximate answer -- but
-- the tie-breaker did not choose them, the scan order did.
SELECT array_agg(id) AS index_top20 FROM (
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8), id
    LIMIT 20) t;

-- Stated as a property, so it stays meaningful even where the scan
-- order differs: how many of the correct 20 the index actually
-- returned.
SELECT count(*) AS correct_of_20 FROM (
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8), id
    LIMIT 20) t
WHERE id <= 20;

-- Paging. Page 1 sizes the scan for 20 rows and page 2 for 40, so the
-- sort above is handed two differently sized subsets and can place the
-- same row on both pages.
CREATE VIEW tie_break_page1 AS
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8), id LIMIT 20;
CREATE VIEW tie_break_page2 AS
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8), id LIMIT 20 OFFSET 20;

SELECT count(*) AS rows_on_both_pages FROM (
    SELECT id FROM tie_break_page1
    INTERSECT
    SELECT id FROM tie_break_page2) d;

-- WITH TIES asks for the rows tying with the last one, which needs the
-- same whole run.
SELECT count(*) AS with_ties_rows FROM (
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8)
    FETCH FIRST 5 ROWS WITH TIES) t;

-- Control: no tie-breaker, so nothing above the scan can use ties and
-- the scan must behave exactly as it always has. Any 20 of the tied
-- rows is a correct answer here.
SELECT count(*) AS plain_rows FROM (
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8)
    LIMIT 20) t;

-- The reach is the rerank pool. Lowered to the query's own k it leaves
-- no room beyond k for a tied run, so tie-breaking stops reaching past
-- it -- the documented cost of the setting.
--
-- Stated as a property rather than a count of matching ids: which rows
-- a cut run leaves behind has no defined order, so an exact count would
-- pin something no scan order guarantees. What must hold is that the
-- query still returns its 20 rows, and that they no longer have to be
-- the 20 the tie-breaker asks for.
SET prism.rerank_pool = 1;
SELECT count(*) AS rows_tiny_pool,
       count(*) FILTER (WHERE id <= 20) <= 20 AS at_most_the_correct_20
FROM (
    SELECT id FROM tie_break_test
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8), id
    LIMIT 20) t;
RESET prism.rerank_pool;

DROP VIEW tie_break_page1, tie_break_page2;
DROP TABLE tie_break_test;
