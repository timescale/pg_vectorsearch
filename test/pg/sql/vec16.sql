-- Halfvec type I/O, casts, comparison

-- Basic I/O
SELECT '[1,2,3]'::vec16;
SELECT '[1.5,-2.5,0]'::vec16;
SELECT '[0]'::vec16;

-- Typmod
SELECT '[1,2,3]'::vec16(3);

-- Typmod mismatch
SELECT '[1,2,3]'::vec16(2); -- error

-- Empty vec16
SELECT '[]'::vec16; -- error

-- Bad syntax
SELECT '1,2,3'::vec16; -- error: missing bracket
SELECT '[1 2]'::vec16; -- error: missing comma
SELECT '[1,2]xyz'::vec16; -- error: trailing content
SELECT '[1,2,'::vec16; -- error: unterminated

-- Leading/trailing whitespace
SELECT '  [1,2,3]  '::vec16;

-- Spaces between elements
SELECT '[ 1 , 2 , 3 ]'::vec16;

-- Table storage
CREATE TABLE t_hvec (id serial, v vec16(3));
INSERT INTO t_hvec (v) VALUES ('[1,0,0]'), ('[0,1,0]'), ('[0,0,1]');
SELECT * FROM t_hvec ORDER BY id;

-- Halfvec to vec32 cast
SELECT ('[1,2,3]'::vec16)::vec32;

-- Vector to vec16 cast
SELECT ('[1,2,3]'::vec32)::vec16;

-- Array cast
SELECT ARRAY[1.0,2.0,3.0]::real[]::vec16;

-- Array cast from float8
SELECT ARRAY[1.0,2.0,3.0]::float8[]::vec16;

-- Array cast errors
SELECT ARRAY[1.0, NULL, 3.0]::real[]::vec16; -- error: null
SELECT '{}'::real[]::vec16; -- error: empty

-- A value float16 cannot hold is refused on every way into vec16, not
-- stored as infinity. 65519 still rounds down to 65504, the largest
-- float16; 65520 rounds to infinity.
SELECT '[65504,-65504,65519]'::vec16;
SELECT '[1,65520]'::vec16; -- error
SELECT '[1,-70000]'::vec16; -- error
SELECT '[70000,1]'::vec32::vec16; -- error
SELECT ARRAY[70000,1]::real[]::vec16; -- error
SELECT ARRAY[1e6,1]::float8[]::vec16; -- error

-- Comparison operators (all six)
SELECT '[1,2,3]'::vec16 < '[1,2,4]'::vec16;
SELECT '[1,2,3]'::vec16 <= '[1,2,3]'::vec16;
SELECT '[1,2,3]'::vec16 = '[1,2,3]'::vec16;
SELECT '[1,2,3]'::vec16 <> '[1,2,4]'::vec16;
SELECT '[1,2,3]'::vec16 >= '[1,2,3]'::vec16;
SELECT '[1,2,3]'::vec16 > '[1,2,2]'::vec16;

-- ORDER BY (btree opclass)
SELECT v FROM t_hvec ORDER BY v;

-- Utility
SELECT vec16_dims('[1,2,3]'::vec16);
SELECT vector_dims('[1,2,3]'::vec16);
SELECT l2_norm('[3,4]'::vec16);
-- vec32_dims takes a vec16 through the implicit cast to vec32
SELECT vec32_dims('[1,2,3]'::vec16);

DROP TABLE t_hvec;

-- Binary I/O, used by binary COPY and binary parameters/results. Wire format:
-- dim int16, a reserved int16 that must be 0, then dim binary16
-- values, all big-endian. recv_as() runs the type's receive function on raw
-- bytes, so malformed values can be fed in, and returns the value's send
-- bytes, so a round trip is compared bit for bit.
CREATE FUNCTION recv_as(bytea, regtype, int DEFAULT -1) RETURNS bytea
    AS '$libdir/pgvs_test_helpers', 'vs_test_recv_as' LANGUAGE C STRICT;
SELECT vec16_send('[1,-2,0.5]'::vec16);
-- Received values re-encode to the same bits: -0, the smallest and largest
-- subnormals, the smallest normal and the largest finite magnitude.
SELECT recv_as(b, 'vec16') = b AS round_trips
    FROM (VALUES ('\x000100008000'::bytea), ('\x00020000000103ff'::bytea),
                 ('\x000200000400fbff'::bytea), (vec16_send('[1,-2,0.5]'::vec16))) AS t(b);
-- Arrays of vec16 use the element's receive function.
SELECT recv_as(array_send(a), 'vec16[]') = array_send(a) AS array_round_trips
    FROM (VALUES (ARRAY['[1,2]', '[-0.5,65504]']::vec16[])) AS t(a);
-- typmod is checked.
SELECT recv_as(vec16_send('[1,2,3]'::vec16), 'vec16', 3) = vec16_send('[1,2,3]'::vec16) AS typmod_ok;
SELECT recv_as(vec16_send('[1,2,3]'::vec16), 'vec16', 2); -- error
-- Header and values are validated before use.
SELECT recv_as('\x00000000', 'vec16'); -- error: no dimensions
SELECT recv_as('\xffff0000', 'vec16'); -- error: negative dim
SELECT recv_as('\x80000000', 'vec16'); -- error: negative dim (sign bit)
SELECT recv_as('\x3e810000', 'vec16'); -- error: 16001 dimensions
SELECT recv_as('\x000100013c00', 'vec16'); -- error: reserved field
SELECT recv_as('\x000100007e00', 'vec16'); -- error: NaN
SELECT recv_as('\x000100007c00', 'vec16'); -- error: infinite
SELECT recv_as('\x000200003c00', 'vec16'); -- error: too few values
SELECT recv_as('\x000100003c003c00', 'vec16'); -- error: trailing bytes
DROP FUNCTION recv_as(bytea, regtype, int);
