-- Zero-norm vectors under cosine.
--
-- A zero vec32 has no direction, so its cosine distance to anything
-- is undefined (NaN) and it can never be a nearest neighbor. Naively
-- indexed, its quantized estimate looks mid-range from every query --
-- an impostor entering the top-k threshold heap and pruning genuine
-- neighbors -- and in the clustering sample it drags centroids toward
-- the origin. The build and inserts encode such rows as unreachable
-- and keep them out of the sample; queries must return only real
-- neighbors, unaffected by the zero rows.
--
-- Vectors span a grid of distinct directions (x, y) so cosine
-- distances are well separated (near-collinear vectors collapse into
-- float ties and make top-k order meaningless).

-- Small tables, so a sequential scan is the plan the cost model correctly
-- prefers and the scans below are forced through the index. The rows come
-- back either way, so the plan is pinned once here: a silent fallback to a
-- sequential scan then fails rather than passes.
SET enable_seqscan = off;

CREATE TABLE zv (id int, v vec32(8));
INSERT INTO zv
SELECT x * 100 + y, ('[' || x || ',' || y || ',0,0,0,0,0,0]')::vec32
FROM generate_series(1, 25) x, generate_series(1, 25) y;
-- Sprinkle zero vectors through the heap.
INSERT INTO zv SELECT 10000 + g, '[0,0,0,0,0,0,0,0]'::vec32
FROM generate_series(1, 20) g;
-- A tiny vector is not a zero vector. Its direction (500, 3) is its own.
INSERT INTO zv VALUES (30000, '[500e-30,3e-30,0,0,0,0,0,0]');
CREATE INDEX zv_idx ON zv USING prism (v vec32_cosine_ops);

SET prism.nprobe = 64;
-- Nearest direction to (13.05, 17.02) is (13, 17) -- a direction
-- with no collinear multiple inside the grid; no zero-vec32 ids,
-- no NaN fallout.
EXPLAIN (COSTS OFF)
SELECT id FROM zv
    ORDER BY v <=> '[13.05,17.02,0,0,0,0,0,0]'
    LIMIT 1;
SELECT id FROM zv ORDER BY v <=> '[13.05,17.02,0,0,0,0,0,0]' LIMIT 1;

-- Inserted zero vectors are likewise unreachable, and inserted real
-- vectors keep working alongside them: direction (3, 500) is far from
-- every grid direction.
INSERT INTO zv VALUES (20000, '[0,0,0,0,0,0,0,0]');
INSERT INTO zv VALUES (20001, '[3,500,0,0,0,0,0,0]');
SELECT id FROM zv ORDER BY v <=> '[3,500,0,0,0,0,0,0]' LIMIT 1;

-- Tiny rows are reachable, whether built into the index or inserted.
INSERT INTO zv VALUES (30001, '[1e-30,-1e-30,0,0,0,0,0,0]');
SELECT id FROM zv ORDER BY v <=> '[500,3,0,0,0,0,0,0]' LIMIT 1;
SELECT id FROM zv ORDER BY v <=> '[1,-1,0,0,0,0,0,0]' LIMIT 1;

-- The zero rows are still physically indexed (entries counted), just
-- never returned.
SELECT sum(entry_count) >= 647 AS all_rows_indexed
FROM prism_posting_pages('zv_idx');

-- A zero query has no direction either. Every row ties, so any rows answer
-- it, each at a NaN distance.
SELECT count(*) AS rows, bool_and(d = 'NaN') AS all_nan
FROM (SELECT v <=> '[0,0,0,0,0,0,0,0]' AS d FROM zv
      ORDER BY v <=> '[0,0,0,0,0,0,0,0]' LIMIT 5) t;

-- A query of any magnitude has a direction and finds its neighbors.
SELECT id, v <=> '[13.05e-30,17.02e-30,0,0,0,0,0,0]' < 1e-4 AS near
FROM zv ORDER BY v <=> '[13.05e-30,17.02e-30,0,0,0,0,0,0]' LIMIT 1;

VACUUM zv;
-- squawk-ignore require-concurrent-reindex
REINDEX INDEX zv_idx;
SELECT id FROM zv ORDER BY v <=> '[13.05,17.02,0,0,0,0,0,0]' LIMIT 1;

RESET enable_seqscan;
DROP TABLE zv;
