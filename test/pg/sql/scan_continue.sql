-- A scan that is asked for more rows than its top-k carries on with the
-- rows it scored.

CREATE TABLE scan_continue (id int, grp int, v vec32(8))
    WITH (autovacuum_enabled = off);
INSERT INTO scan_continue
    SELECT i, i % 5,
           format('[%s,%s,%s,%s,%s,%s,%s,%s]',
                  i % 19, i % 7, i % 5, i % 3, i % 11, i % 13, i % 2, i % 17)
               ::vec32
    FROM generate_series(1, 2000) i;
CREATE INDEX scan_continue_idx ON scan_continue USING prism (v)
    WITH (nlist = 16);
ANALYZE scan_continue;

SET enable_seqscan = off;
SET prism.nprobe = 16;
-- A top-k of 10, whatever the query's LIMIT and filter would size it to.
SET prism.query_limit = 10;

-- EXPLAIN's numbers for one query: the top-k the scan was sized for and
-- the rows it reranked.
CREATE FUNCTION scan_continue_stats(q text, OUT top_k int, OUT reranked int,
                                    OUT results int)
    LANGUAGE plpgsql AS $$
DECLARE
    j jsonb;
BEGIN
    EXECUTE 'EXPLAIN (ANALYZE, VERBOSE, COSTS OFF, FORMAT JSON) ' || q
    INTO j;
    j := jsonb_path_query_first(j, '$.** ? (exists(@."Prism"))."Prism"');
    top_k := (j->>'Top-K')::int;
    reranked := (j->>'Rerank Candidates')::int;
    results := (j->>'Rerank Results')::int;
END $$;

-- The filter keeps one row in five, so a top-k of 10 cannot fill a LIMIT
-- of 10. The index scan still does, because it carries on.
EXPLAIN (COSTS OFF)
    SELECT id FROM scan_continue WHERE grp = 0
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) LIMIT 10;
SELECT count(*) AS filtered_rows, bool_and(grp = 0) AS all_pass_filter FROM (
    SELECT grp FROM scan_continue WHERE grp = 0
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) LIMIT 10) t;

-- It reranked more rows to get there than the same query without the
-- filter. The pool is set to the top-k so that the first rerank is the
-- same ten rows for both.
SET prism.rerank_pool = 10;
SELECT f.top_k, u.reranked AS unfiltered_reranked,
       f.reranked > u.reranked AS filter_reranked_more,
       f.results > f.top_k AS continued_results
FROM scan_continue_stats($q$
    SELECT id FROM scan_continue WHERE grp = 0
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) LIMIT 10$q$) f,
     scan_continue_stats($q$
    SELECT id FROM scan_continue
    ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) LIMIT 10$q$) u;
RESET prism.rerank_pool;

-- Unique relies on equal distances being adjacent. Materialize the result
-- in a table so the duplicate check cannot inherit the scan's ordering.
EXPLAIN (COSTS OFF)
    SELECT DISTINCT v <-> '[1,1,1,1,1,1,1,1]'::vec32 AS d
    FROM scan_continue ORDER BY d;
CREATE TEMP TABLE distances AS
    SELECT DISTINCT v <-> '[1,1,1,1,1,1,1,1]'::vec32 AS d
    FROM scan_continue ORDER BY d;
SELECT count(*) > 10 AND count(*) = count(DISTINCT d) AS unique_distances
FROM distances;
DROP TABLE distances;

-- Check the order across the whole scan, including batch boundaries.
CREATE TEMP TABLE pulled AS
    SELECT row_number() OVER () AS rn, id, d FROM (
        SELECT id, v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) AS d
        FROM scan_continue
        ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8)) t;
SELECT count(*) > 10 AS more_than_top_k,
       count(*) = count(DISTINCT id) AS no_row_twice FROM pulled;
SELECT bool_and(sorted) AS scan_sorted FROM (
    SELECT d >= lag(d) OVER (ORDER BY rn) AS sorted
    FROM pulled) t;
SELECT array_agg(id ORDER BY rn) = (
    SELECT array_agg(id) FROM (
        SELECT id FROM scan_continue
        ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) LIMIT 10) k)
    AS first_batch_is_top_k
FROM pulled WHERE rn <= 10;

-- Deleted rows that vacuum has not removed are still in the index and
-- are dropped when they are reranked. With most of the ten nearest rows
-- deleted, the first rerank finds too few rows for the top-k. The scan
-- takes more before it makes the first batch, so the rows of the LIMIT
-- still come in exact order.
DELETE FROM scan_continue
    WHERE id IN (SELECT id FROM pulled WHERE rn IN (1, 2, 3, 5, 6, 8, 9));
SET prism.rerank_pool = 10;
SELECT count(*) AS live_top_k, bool_and(sorted) AS in_order FROM (
    SELECT d >= lag(d) OVER (ORDER BY rn) AS sorted FROM (
        SELECT row_number() OVER () AS rn, d FROM (
            SELECT v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) AS d
            FROM scan_continue
            ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8) LIMIT 10) s) t) u;
RESET prism.rerank_pool;

-- Leave only five live candidates, so whole reranks come back empty.
-- Include any rows skipped to preserve distance order in the deletion.
CREATE TEMP TABLE doomed AS
    SELECT id FROM scan_continue WHERE id NOT IN (
        SELECT id FROM pulled ORDER BY rn DESC LIMIT 5);
DELETE FROM scan_continue WHERE id IN (SELECT id FROM doomed);
SET prism.rerank_pool = 10;
SELECT count(*) AS live_rows_found,
       count(*) FILTER (WHERE id IN (SELECT id FROM doomed)) AS dead_rows
FROM (SELECT id FROM scan_continue
      ORDER BY v <-> '[1,1,1,1,1,1,1,1]'::vec32(8)) t;

-- At the centroid the distance has zero error. The rerank still has to
-- check visibility before counting a row toward the first batch.
CREATE TEMP TABLE tied16 (id int, v vec16(8));
INSERT INTO tied16
    SELECT i, array_fill((i % 2 * 2 - 1)::real, ARRAY[8])::vec16
    FROM generate_series(1, 200) i;
CREATE INDEX tied16_idx ON tied16 USING prism (v)
    WITH (nlist = 1, soar_lambda = 0);
DELETE FROM tied16 WHERE id <= 195;
SELECT reranked > top_k AS refilled, results AS visible_rows
FROM scan_continue_stats($q$
    SELECT id FROM tied16 ORDER BY v <-> '[0,0,0,0,0,0,0,0]'::vec16
    FETCH FIRST 10 ROWS WITH TIES$q$);
DROP TABLE tied16;
RESET prism.rerank_pool;

RESET prism.query_limit;
RESET prism.nprobe;
RESET enable_seqscan;
DROP FUNCTION scan_continue_stats(text);
DROP TABLE pulled, doomed;
DROP TABLE scan_continue;
