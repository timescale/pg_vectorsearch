/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * vec16_pg.c - PostgreSQL functions for the vec16 type
 *
 * Type I/O, distance functions, comparison operators, casts.
 * Distance functions convert to float32 then delegate to SIMD core.
 */

#include <postgres.h>

#include <catalog/pg_type.h>
#include <common/shortest_dec.h>
#include <fmgr.h>
#include <lib/stringinfo.h>
#include <libpq/pqformat.h>
#include <utils/array.h>
#include <utils/float.h>

#include "algo/distance.h"
#include "support_pg.h"

/* Stack threshold for float32 conversion buffers (4 KB = 1024 floats) */
#define VEC16_STACK_DIM 1024

/* ----------------------------------------------------------------
 * Helper: convert vec16 to Vec32Ref with float32 buffer.
 * Uses stack allocation for small dims, palloc for large.
 * ---------------------------------------------------------------- */

#define HALFVEC_TO_FLOAT(hv, buf_name, ref_name)                          \
	float  buf_name##_stack[VEC16_STACK_DIM];                             \
	float *buf_name = ((hv)->dim <= VEC16_STACK_DIM)                      \
							? buf_name##_stack                            \
							: (float *)palloc((hv)->dim * sizeof(float)); \
	vs_half_to_float_array((hv)->x, buf_name, (hv)->dim);                 \
	Vec32Ref ref_name = {.data = buf_name, .dim = (Dimension)(hv)->dim}

#define HALFVEC_FREE_BUF(hv, buf_name)   \
	do                                   \
	{                                    \
		if ((hv)->dim > VEC16_STACK_DIM) \
			pfree(buf_name);             \
	} while (0)

/* ----------------------------------------------------------------
 * Type I/O
 * ---------------------------------------------------------------- */

/*
 * Narrow dim floats into a vec16's elements, refusing a value float16 cannot
 * hold (beyond about ±65504) as pgvector's halfvec does. The inputs are
 * already checked to be finite.
 */
static void
vec16_narrow(const float *src, half *dst, Dimension dim)
{
	uint32_t bad = vs_float_to_half_array_checked(src, dst, dim);

	if (unlikely(bad < dim))
	{
		char buf[FLOAT_SHORTEST_DECIMAL_LEN];

		float_to_shortest_decimal_buf(src[bad], buf);
		ereport(ERROR,
				(errcode(ERRCODE_NUMERIC_VALUE_OUT_OF_RANGE),
				 errmsg("\"%s\" is out of range for type vec16", buf)));
	}
}

PG_FUNCTION_INFO_V1(vs_vec16_in);

Datum
vs_vec16_in(PG_FUNCTION_ARGS)
{
	char *str	 = PG_GETARG_CSTRING(0);
	int32 typmod = PG_GETARG_INT32(2);
	float values[VEC32_MAX_DIM];
	int	  dim = 0;
	char *p	  = str;

	while (*p && (*p == ' ' || *p == '\t'))
		p++;
	if (*p != '[')
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
				 errmsg("vec16 must start with \"[\"")));
	p++;

	while (*p)
	{
		while (*p == ' ' || *p == '\t')
			p++;
		if (*p == ']')
			break;

		if (dim > 0)
		{
			if (*p != ',')
				ereport(ERROR,
						(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
						 errmsg("expected \",\" or \"]\" in vec16")));
			p++;
			while (*p == ' ' || *p == '\t')
				p++;
		}

		if (dim >= VEC32_MAX_DIM)
			ereport(ERROR,
					(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
					 errmsg("vec16 cannot have more than %d dimensions",
							VEC32_MAX_DIM)));

		char *end;
		errno	  = 0;
		float val = strtof(p, &end);
		if (end == p || errno == ERANGE)
			ereport(ERROR,
					(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
					 errmsg("invalid input syntax for type vec16: \"%s\"",
							str)));

		vs_pg_check_value_finite(val);
		values[dim++] = val;
		p			  = end;
	}

	if (*p != ']')
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
				 errmsg("vec16 must end with \"]\"")));
	p++;

	while (*p == ' ' || *p == '\t')
		p++;
	if (*p != '\0')
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_TEXT_REPRESENTATION),
				 errmsg("unexpected characters after \"]\" in vec16")));

	if (dim < 1)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("vec16 must have at least 1 dimension")));

	vs_pg_check_expected_dim(dim, typmod);

	Vec16 *result = vs_pg_vec16_alloc(dim);
	vec16_narrow(values, result->x, dim);

	PG_RETURN_VEC16_P(result);
}

PG_FUNCTION_INFO_V1(vs_vec16_out);

Datum
vs_vec16_out(PG_FUNCTION_ARGS)
{
	Vec16		  *v = PG_GETARG_VEC16_P(0);
	StringInfoData buf;

	initStringInfo(&buf);
	appendStringInfoChar(&buf, '[');

	for (int i = 0; i < v->dim; i++)
	{
		if (i > 0)
			appendStringInfoChar(&buf, ',');
		appendStringInfo(&buf, "%g", vs_half_to_float(v->x[i]));
	}

	appendStringInfoChar(&buf, ']');

	PG_RETURN_CSTRING(buf.data);
}

/*
 * Binary I/O, used by binary COPY and by clients that request binary
 * results. The wire format is: dim (int16), a reserved int16 that must be
 * zero, then dim IEEE 754 binary16 values, each sent as its 16 bits in
 * network byte order. That is the layout pgvector uses for halfvec, so a
 * client's halfvec codec can be registered for this type.
 */
static inline uint16
vec16_half_bits(half h)
{
	uint16 bits;

	memcpy(&bits, &h, sizeof(bits));
	return bits;
}

static inline half
vec16_half_from_bits(uint16 bits)
{
	half h;

	memcpy(&h, &bits, sizeof(h));
	return h;
}

PG_FUNCTION_INFO_V1(vs_vec16_recv);

Datum
vs_vec16_recv(PG_FUNCTION_ARGS)
{
	StringInfo buf	  = (StringInfo)PG_GETARG_POINTER(0);
	int32	   typmod = PG_GETARG_INT32(2);
	int		   dim	  = (int16)pq_getmsgint(buf, sizeof(int16));
	int		   unused = (int16)pq_getmsgint(buf, sizeof(int16));

	/* Validate the header before allocating from it, with the same
	 * dimension limits and messages as the text input. */
	if (dim < 1)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("vec16 must have at least 1 dimension")));
	if (dim > VEC32_MAX_DIM)
		ereport(ERROR,
				(errcode(ERRCODE_PROGRAM_LIMIT_EXCEEDED),
				 errmsg("vec16 cannot have more than %d dimensions",
						VEC32_MAX_DIM)));
	vs_pg_check_expected_dim(dim, typmod);
	if (unused != 0)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_BINARY_REPRESENTATION),
				 errmsg("invalid binary representation for vec16"),
				 errdetail("Reserved field is %d, expected 0.", unused)));

	Vec16 *result = vs_pg_vec16_alloc(dim);
	for (int i = 0; i < dim; i++)
	{
		half h = vec16_half_from_bits(
				(uint16)pq_getmsgint(buf, sizeof(uint16)));

		/* The text input rejects these too. */
		if (vs_half_is_nan(h) || vs_half_is_inf(h))
			ereport(ERROR,
					(errcode(ERRCODE_DATA_EXCEPTION),
					 errmsg("%s value not allowed in vec16",
							vs_half_is_nan(h) ? "NaN" : "infinite")));
		result->x[i] = h;
	}

	PG_RETURN_VEC16_P(result);
}

PG_FUNCTION_INFO_V1(vs_vec16_send);

Datum
vs_vec16_send(PG_FUNCTION_ARGS)
{
	Vec16		  *v = PG_GETARG_VEC16_P(0);
	StringInfoData buf;

	pq_begintypsend(&buf);
	pq_sendint16(&buf, (uint16)v->dim);
	pq_sendint16(&buf, (uint16)v->unused);
	for (int i = 0; i < v->dim; i++)
		pq_sendint16(&buf, vec16_half_bits(v->x[i]));

	PG_RETURN_BYTEA_P(pq_endtypsend(&buf));
}

PG_FUNCTION_INFO_V1(vs_vec16_typmod_in);

Datum
vs_vec16_typmod_in(PG_FUNCTION_ARGS)
{
	ArrayType *ta = PG_GETARG_ARRAYTYPE_P(0);
	int		   n;
	int32	  *tl = ArrayGetIntegerTypmods(ta, &n);

	if (n != 1)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_PARAMETER_VALUE),
				 errmsg("invalid type modifier")));

	int dim = tl[0];

	vs_pg_check_dim_valid(dim);

	PG_RETURN_INT32(dim);
}

/* ----------------------------------------------------------------
 * Distance functions
 * ---------------------------------------------------------------- */

PG_FUNCTION_INFO_V1(vs_vec16_l2_distance);

Datum
vs_vec16_l2_distance(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);

	vs_pg_check_dims_match(a->dim, b->dim);

	HALFVEC_TO_FLOAT(a, buf_a, ra);
	HALFVEC_TO_FLOAT(b, buf_b, rb);

	double res = sqrt((double)vs_distance_l2(ra, rb));

	HALFVEC_FREE_BUF(a, buf_a);
	HALFVEC_FREE_BUF(b, buf_b);

	PG_RETURN_FLOAT8(res);
}

PG_FUNCTION_INFO_V1(vs_vec16_inner_product);

Datum
vs_vec16_inner_product(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);

	vs_pg_check_dims_match(a->dim, b->dim);

	HALFVEC_TO_FLOAT(a, buf_a, ra);
	HALFVEC_TO_FLOAT(b, buf_b, rb);

	double res = (double)(-vs_distance_ip(ra, rb));

	HALFVEC_FREE_BUF(a, buf_a);
	HALFVEC_FREE_BUF(b, buf_b);

	PG_RETURN_FLOAT8(res);
}

PG_FUNCTION_INFO_V1(vs_vec16_cosine_distance);

Datum
vs_vec16_cosine_distance(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);

	vs_pg_check_dims_match(a->dim, b->dim);

	HALFVEC_TO_FLOAT(a, buf_a, ra);
	HALFVEC_TO_FLOAT(b, buf_b, rb);

	double res = (double)vs_distance_cosine(ra, rb);

	HALFVEC_FREE_BUF(a, buf_a);
	HALFVEC_FREE_BUF(b, buf_b);

	PG_RETURN_FLOAT8(res);
}

/* Private distance functions for operators */

PG_FUNCTION_INFO_V1(vs_vec16_l2_squared_distance);

Datum
vs_vec16_l2_squared_distance(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);

	vs_pg_check_dims_match(a->dim, b->dim);

	HALFVEC_TO_FLOAT(a, buf_a, ra);
	HALFVEC_TO_FLOAT(b, buf_b, rb);

	double res = (double)vs_distance_l2(ra, rb);

	HALFVEC_FREE_BUF(a, buf_a);
	HALFVEC_FREE_BUF(b, buf_b);

	PG_RETURN_FLOAT8(res);
}

PG_FUNCTION_INFO_V1(vs_vec16_negative_inner_product);

Datum
vs_vec16_negative_inner_product(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);

	vs_pg_check_dims_match(a->dim, b->dim);

	HALFVEC_TO_FLOAT(a, buf_a, ra);
	HALFVEC_TO_FLOAT(b, buf_b, rb);

	double res = (double)vs_distance_ip(ra, rb);

	HALFVEC_FREE_BUF(a, buf_a);
	HALFVEC_FREE_BUF(b, buf_b);

	PG_RETURN_FLOAT8(res);
}

/* ----------------------------------------------------------------
 * Comparison functions (for btree opclass)
 * ---------------------------------------------------------------- */

static int
vec16_cmp_internal(Vec16 *a, Vec16 *b)
{
	int min_dim = (a->dim < b->dim) ? a->dim : b->dim;

	for (int i = 0; i < min_dim; i++)
	{
		float fa = vs_half_to_float(a->x[i]);
		float fb = vs_half_to_float(b->x[i]);
		if (fa < fb)
			return -1;
		if (fa > fb)
			return 1;
	}

	if (a->dim < b->dim)
		return -1;
	if (a->dim > b->dim)
		return 1;

	return 0;
}

PG_FUNCTION_INFO_V1(vs_vec16_cmp);

Datum
vs_vec16_cmp(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);
	PG_RETURN_INT32(vec16_cmp_internal(a, b));
}

PG_FUNCTION_INFO_V1(vs_vec16_lt);

Datum
vs_vec16_lt(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);
	PG_RETURN_BOOL(vec16_cmp_internal(a, b) < 0);
}

PG_FUNCTION_INFO_V1(vs_vec16_le);

Datum
vs_vec16_le(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);
	PG_RETURN_BOOL(vec16_cmp_internal(a, b) <= 0);
}

PG_FUNCTION_INFO_V1(vs_vec16_eq);

Datum
vs_vec16_eq(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);
	PG_RETURN_BOOL(vec16_cmp_internal(a, b) == 0);
}

PG_FUNCTION_INFO_V1(vs_vec16_ne);

Datum
vs_vec16_ne(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);
	PG_RETURN_BOOL(vec16_cmp_internal(a, b) != 0);
}

PG_FUNCTION_INFO_V1(vs_vec16_ge);

Datum
vs_vec16_ge(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);
	PG_RETURN_BOOL(vec16_cmp_internal(a, b) >= 0);
}

PG_FUNCTION_INFO_V1(vs_vec16_gt);

Datum
vs_vec16_gt(PG_FUNCTION_ARGS)
{
	Vec16 *a = PG_GETARG_VEC16_P(0);
	Vec16 *b = PG_GETARG_VEC16_P(1);
	PG_RETURN_BOOL(vec16_cmp_internal(a, b) > 0);
}

/* ----------------------------------------------------------------
 * Utility functions
 * ---------------------------------------------------------------- */

PG_FUNCTION_INFO_V1(vs_vec16_dims);

Datum
vs_vec16_dims(PG_FUNCTION_ARGS)
{
	Vec16 *v = PG_GETARG_VEC16_P(0);
	PG_RETURN_INT32(v->dim);
}

PG_FUNCTION_INFO_V1(vs_vec16_norm);

Datum
vs_vec16_norm(PG_FUNCTION_ARGS)
{
	Vec16 *v   = PG_GETARG_VEC16_P(0);
	double res = 0.0;

	for (int i = 0; i < v->dim; i++)
	{
		double val = (double)vs_half_to_float(v->x[i]);
		res += val * val;
	}

	PG_RETURN_FLOAT8(sqrt(res));
}

/* ----------------------------------------------------------------
 * Cast functions
 * ---------------------------------------------------------------- */

PG_FUNCTION_INFO_V1(vs_vec16);

Datum
vs_vec16(PG_FUNCTION_ARGS)
{
	Vec16 *v	  = PG_GETARG_VEC16_P(0);
	int32  typmod = PG_GETARG_INT32(1);

	vs_pg_check_expected_dim(v->dim, typmod);

	PG_RETURN_VEC16_P(v);
}

PG_FUNCTION_INFO_V1(vs_vec16_to_vec32);

Datum
vs_vec16_to_vec32(PG_FUNCTION_ARGS)
{
	Vec16 *hv	  = PG_GETARG_VEC16_P(0);
	int32  typmod = PG_GETARG_INT32(1);

	vs_pg_check_expected_dim(hv->dim, typmod);

	Vec32 *result = vs_pg_vec32_alloc(hv->dim);
	vs_half_to_float_array(hv->x, result->x, hv->dim);

	PG_RETURN_VEC32_P(result);
}

PG_FUNCTION_INFO_V1(vs_vec32_to_vec16);

Datum
vs_vec32_to_vec16(PG_FUNCTION_ARGS)
{
	Vec32 *v	  = PG_GETARG_VEC32_P(0);
	int32  typmod = PG_GETARG_INT32(1);

	vs_pg_check_expected_dim(v->dim, typmod);

	Vec16 *result = vs_pg_vec16_alloc(v->dim);
	vec16_narrow(v->x, result->x, v->dim);

	PG_RETURN_VEC16_P(result);
}

PG_FUNCTION_INFO_V1(vs_array_to_vec16);

Datum
vs_array_to_vec16(PG_FUNCTION_ARGS)
{
	ArrayType *arr	  = PG_GETARG_ARRAYTYPE_P(0);
	int32	   typmod = PG_GETARG_INT32(1);
	Oid		   elemtype;
	int		   ndims;
	int		  *dims;
	int		   dim;
	Datum	  *elems;
	bool	  *nulls;
	int		   nelems;

	elemtype = ARR_ELEMTYPE(arr);
	ndims	 = ARR_NDIM(arr);

	if (ndims > 1)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("array must be 1-D")));

	if (ndims == 0)
		ereport(ERROR,
				(errcode(ERRCODE_DATA_EXCEPTION),
				 errmsg("array must not be empty")));

	dims = ARR_DIMS(arr);
	dim	 = dims[0];

	vs_pg_check_dim_valid(dim);
	vs_pg_check_expected_dim(dim, typmod);

	/*
	 * Only the two element types the SQL overloads declare. Deriving the
	 * element shape from "not float4" would hand deconstruct_array the
	 * wrong length for any other type.
	 */
	if (elemtype != FLOAT4OID && elemtype != FLOAT8OID)
		ereport(ERROR,
				(errcode(ERRCODE_DATATYPE_MISMATCH),
				 errmsg("unsupported array element type")));

	deconstruct_array(
			arr,
			elemtype,
			(elemtype == FLOAT4OID) ? sizeof(float4) : sizeof(float8),
			(elemtype == FLOAT4OID) ? true : FLOAT8PASSBYVAL,
			(elemtype == FLOAT4OID) ? TYPALIGN_INT : TYPALIGN_DOUBLE,
			&elems,
			&nulls,
			&nelems);

	/* Convert via float32 intermediate */
	float *floats = (float *)palloc(dim * sizeof(float));
	for (int i = 0; i < dim; i++)
	{
		if (nulls[i])
			ereport(ERROR,
					(errcode(ERRCODE_NULL_VALUE_NOT_ALLOWED),
					 errmsg("array must not contain nulls")));

		if (elemtype == FLOAT4OID)
			floats[i] = DatumGetFloat4(elems[i]);
		else
			floats[i] = (float)DatumGetFloat8(elems[i]);

		vs_pg_check_value_finite(floats[i]);
	}

	Vec16 *result = vs_pg_vec16_alloc(dim);
	vec16_narrow(floats, result->x, dim);

	pfree(floats);

	PG_RETURN_VEC16_P(result);
}
