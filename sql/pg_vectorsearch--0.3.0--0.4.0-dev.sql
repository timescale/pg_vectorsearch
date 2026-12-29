/*
 * pg_vectorsearch 0.3.0 -> 0.4.0-dev
 */

-- complain if script is sourced in psql, rather than via ALTER EXTENSION
\echo Use "ALTER EXTENSION pg_vectorsearch UPDATE" to load this file.\quit

-- =====================================================================
-- Binary I/O for vec32 and vec16, for binary COPY and binary results.
-- =====================================================================

CREATE FUNCTION vec32_recv(internal, oid, integer) RETURNS vec32
    AS 'MODULE_PATHNAME', 'vs_vec32_recv'
    LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION vec32_send(vec32) RETURNS bytea
    AS 'MODULE_PATHNAME', 'vs_vec32_send'
    LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION vec16_recv(internal, oid, integer) RETURNS vec16
    AS 'MODULE_PATHNAME', 'vs_vec16_recv'
    LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION vec16_send(vec16) RETURNS bytea
    AS 'MODULE_PATHNAME', 'vs_vec16_send'
    LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

ALTER TYPE vec32 SET (RECEIVE = vec32_recv, SEND = vec32_send);
ALTER TYPE vec16 SET (RECEIVE = vec16_recv, SEND = vec16_send);
