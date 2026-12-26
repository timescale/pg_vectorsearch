-- Vector type I/O, typmod, casts, comparison

-- Basic I/O
SELECT '[1,2,3]'::vec32;
SELECT '[1.5,-2.3,0]'::vec32;
SELECT '[0]'::vec32;

-- Typmod
SELECT '[1,2,3]'::vec32(3);

-- Typmod mismatch
SELECT '[1,2,3]'::vec32(2); -- error

-- Empty vec32
SELECT '[]'::vec32; -- error

-- NaN
SELECT '[1,NaN,3]'::vec32; -- error

-- Inf
SELECT '[1,Inf,3]'::vec32; -- error

-- Bad syntax
SELECT '[1,2,'::vec32; -- error
SELECT '1,2,3'::vec32; -- error
SELECT '[1 2]'::vec32; -- error: missing comma
SELECT '[1,2]abc'::vec32; -- error: trailing content

-- Leading/trailing whitespace
SELECT '  [1,2,3]  '::vec32;

-- Spaces between elements
SELECT '[ 1 , 2 , 3 ]'::vec32;

-- Utility functions
SELECT vec32_dims('[1,2,3]'::vec32);
SELECT vector_dims('[1,2,3]'::vec32);
SELECT l2_norm('[3,4]'::vec32);

-- Table storage
CREATE TABLE t_vec (id serial, v vec32(3));
INSERT INTO t_vec (v) VALUES ('[1,0,0]'), ('[0,1,0]'), ('[0,0,1]');
SELECT * FROM t_vec ORDER BY id;

-- Array cast
SELECT ARRAY[1.0,2.0,3.0]::real[]::vec32;
SELECT ARRAY[1.0,2.0,3.0]::float8[]::vec32;

-- Vector to array
SELECT ('[1,2,3]'::vec32)::real[];

-- Array cast errors
SELECT ARRAY[1.0, NULL, 3.0]::real[]::vec32; -- error: null
SELECT '{}'::real[]::vec32; -- error: empty

-- Comparison operators
SELECT '[1,2,3]'::vec32 < '[1,2,4]'::vec32;
SELECT '[1,2,3]'::vec32 = '[1,2,3]'::vec32;
SELECT '[1,2,3]'::vec32 > '[1,2,2]'::vec32;
SELECT '[1,2,3]'::vec32 <> '[1,2,4]'::vec32;
SELECT '[1,2,3]'::vec32 <= '[1,2,3]'::vec32;
SELECT '[1,2,3]'::vec32 >= '[1,2,3]'::vec32;

-- ORDER BY (btree opclass)
SELECT v FROM t_vec ORDER BY v;

DROP TABLE t_vec;

-- Binary I/O, used by binary COPY and binary parameters/results. Wire format:
-- dim int16, a reserved int16 that must be 0, then dim float4
-- values, all big-endian. recv_as() runs the type's receive function on raw
-- bytes, so malformed values can be fed in, and returns the value's send
-- bytes, so a round trip is compared bit for bit.
CREATE FUNCTION recv_as(bytea, regtype, int DEFAULT -1) RETURNS bytea
    AS '$libdir/pgvs_test_helpers', 'vs_test_recv_as' LANGUAGE C STRICT;
SELECT vec32_send('[1,-2,0.5]'::vec32);
-- Received values re-encode to the same bits: -0, the smallest and largest
-- subnormals, the smallest normal, one ULP above 1 and the largest finite value.
SELECT recv_as(b, 'vec32') = b AS round_trips
    FROM (VALUES ('\x0001000080000000'::bytea), ('\x0002000000000001007fffff'::bytea),
                 ('\x00030000008000003f8000017f7fffff'::bytea), (vec32_send('[1,-2,0.5]'::vec32))) AS t(b);
-- Arrays of vec32 use the element's receive function.
SELECT recv_as(array_send(a), 'vec32[]') = array_send(a) AS array_round_trips
    FROM (VALUES (ARRAY['[1,2]', '[-0.5,3e38]']::vec32[])) AS t(a);
-- typmod is checked.
SELECT recv_as(vec32_send('[1,2,3]'::vec32), 'vec32', 3) = vec32_send('[1,2,3]'::vec32) AS typmod_ok;
SELECT recv_as(vec32_send('[1,2,3]'::vec32), 'vec32', 2); -- error
-- Header and values are validated before use.
SELECT recv_as('\x00000000', 'vec32'); -- error: no dimensions
SELECT recv_as('\xffff0000', 'vec32'); -- error: negative dim
SELECT recv_as('\x80000000', 'vec32'); -- error: negative dim (sign bit)
SELECT recv_as('\x3e810000', 'vec32'); -- error: 16001 dimensions
SELECT recv_as('\x000100013f800000', 'vec32'); -- error: reserved field
SELECT recv_as('\x000100007fc00000', 'vec32'); -- error: NaN
SELECT recv_as('\x000100007f800000', 'vec32'); -- error: infinite
SELECT recv_as('\x000200003f800000', 'vec32'); -- error: too few values
SELECT recv_as('\x000100003f8000003f800000', 'vec32'); -- error: trailing bytes
DROP FUNCTION recv_as(bytea, regtype, int);
