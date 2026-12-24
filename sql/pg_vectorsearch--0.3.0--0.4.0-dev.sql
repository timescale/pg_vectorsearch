/*
 * pg_vectorsearch 0.3.0 -> 0.4.0-dev
 */

-- complain if script is sourced in psql, rather than via ALTER EXTENSION
\echo Use "ALTER EXTENSION pg_vectorsearch UPDATE" to load this file.\quit

-- =====================================================================
-- Planner support for the distance functions: prices each call by the
-- vector's dimension and storage instead of a flat procost.
-- =====================================================================

CREATE FUNCTION vs_vec32_distance_support(internal) RETURNS internal
    AS 'MODULE_PATHNAME', 'vs_vec32_distance_support'
    LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

CREATE FUNCTION vs_vec16_distance_support(internal) RETURNS internal
    AS 'MODULE_PATHNAME', 'vs_vec16_distance_support'
    LANGUAGE C IMMUTABLE STRICT PARALLEL SAFE;

ALTER FUNCTION l2_distance(vec32, vec32) SUPPORT vs_vec32_distance_support;
ALTER FUNCTION vec32_l2_squared_distance(vec32, vec32) SUPPORT vs_vec32_distance_support;
ALTER FUNCTION inner_product(vec32, vec32) SUPPORT vs_vec32_distance_support;
ALTER FUNCTION vec32_negative_inner_product(vec32, vec32) SUPPORT vs_vec32_distance_support;
ALTER FUNCTION cosine_distance(vec32, vec32) SUPPORT vs_vec32_distance_support;
ALTER FUNCTION l2_distance(vec16, vec16) SUPPORT vs_vec16_distance_support;
ALTER FUNCTION vec16_l2_squared_distance(vec16, vec16) SUPPORT vs_vec16_distance_support;
ALTER FUNCTION inner_product(vec16, vec16) SUPPORT vs_vec16_distance_support;
ALTER FUNCTION vec16_negative_inner_product(vec16, vec16) SUPPORT vs_vec16_distance_support;
ALTER FUNCTION cosine_distance(vec16, vec16) SUPPORT vs_vec16_distance_support;
