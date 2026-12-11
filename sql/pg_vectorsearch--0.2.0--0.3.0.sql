/*
 * pg_vectorsearch 0.2.0 -> 0.3.0-dev
 */

-- complain if script is sourced in psql, rather than via ALTER EXTENSION
\echo Use "ALTER EXTENSION pg_vectorsearch UPDATE" to load this file.\quit

CREATE FUNCTION prism_auto_nlist(
        row_count bigint, dim integer, target_pages integer DEFAULT 0
    ) RETURNS integer
    AS 'MODULE_PATHNAME', 'vs_auto_nlist'
    LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE
    SET search_path = pg_catalog, pg_temp;
