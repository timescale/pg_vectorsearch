/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * distance_avx2.c - AVX2 SIMD distance implementations
 *
 * Explicit SIMD implementations using AVX2 intrinsics for x86-64 CPUs.
 * Processes 8 floats per iteration (256 bits).
 *
 * Uses per-function target attributes instead of compiler flags to enable
 * AVX2 code generation. This allows the file to be compiled as part of
 * the main build without requiring separate library compilation.
 */

#include <immintrin.h>
#include <math.h>

#include "algo/distance.h"
#include "algo/simd_utils.h"
#include "algo/vecops.h"
#include "core/platform.h"

/*
 * L2 squared distance using AVX2.
 */
VS_TARGET_AVX2 Distance
vs_distance_l2_avx2(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(
				a.dim != b.dim || a.dim == 0 || a.data == NULL ||
				b.data == NULL))
		return -1.0f;

	const float *pa	 = a.data;
	const float *pb	 = b.data;
	Dimension	 dim = a.dim;

	__m256 sum_vec = _mm256_setzero_ps();

	/* Main loop: 8 floats per iteration */
	Dimension i = 0;
	for (; i + 8 <= dim; i += 8)
	{
		__m256 va	= _mm256_loadu_ps(pa + i);
		__m256 vb	= _mm256_loadu_ps(pb + i);
		__m256 diff = _mm256_sub_ps(va, vb);
		sum_vec		= _mm256_fmadd_ps(diff, diff, sum_vec);
	}

	/* Horizontal reduction */
	float sum = vs_horizontal_sum_avx2(sum_vec);

	/* Scalar tail */
	for (; i < dim; i++)
	{
		float diff = pa[i] - pb[i];
		sum += diff * diff;
	}

	return sum;
}

/*
 * Negative inner product using AVX2.
 */
VS_TARGET_AVX2 Distance
vs_distance_ip_avx2(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(
				a.dim != b.dim || a.dim == 0 || a.data == NULL ||
				b.data == NULL))
		return -1.0f;

	const float *pa	 = a.data;
	const float *pb	 = b.data;
	Dimension	 dim = a.dim;

	__m256 dot_vec = _mm256_setzero_ps();

	Dimension i = 0;
	for (; i + 8 <= dim; i += 8)
	{
		__m256 va = _mm256_loadu_ps(pa + i);
		__m256 vb = _mm256_loadu_ps(pb + i);
		dot_vec	  = _mm256_fmadd_ps(va, vb, dot_vec);
	}

	float dot = vs_horizontal_sum_avx2(dot_vec);

	for (; i < dim; i++)
		dot += pa[i] * pb[i];

	return -dot;
}

/*
 * Cosine distance using AVX2.
 */
VS_TARGET_AVX2 Distance
vs_distance_cosine_avx2(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(
				a.dim != b.dim || a.dim == 0 || a.data == NULL ||
				b.data == NULL))
		return -1.0f;

	const float *pa	 = a.data;
	const float *pb	 = b.data;
	Dimension	 dim = a.dim;

	__m256 dot_vec	  = _mm256_setzero_ps();
	__m256 norm_a_vec = _mm256_setzero_ps();
	__m256 norm_b_vec = _mm256_setzero_ps();

	Dimension i = 0;
	for (; i + 8 <= dim; i += 8)
	{
		__m256 va  = _mm256_loadu_ps(pa + i);
		__m256 vb  = _mm256_loadu_ps(pb + i);
		dot_vec	   = _mm256_fmadd_ps(va, vb, dot_vec);
		norm_a_vec = _mm256_fmadd_ps(va, va, norm_a_vec);
		norm_b_vec = _mm256_fmadd_ps(vb, vb, norm_b_vec);
	}

	float dot	 = vs_horizontal_sum_avx2(dot_vec);
	float norm_a = vs_horizontal_sum_avx2(norm_a_vec);
	float norm_b = vs_horizontal_sum_avx2(norm_b_vec);

	for (; i < dim; i++)
	{
		float va = pa[i];
		float vb = pb[i];
		dot += va * vb;
		norm_a += va * va;
		norm_b += vb * vb;
	}

	if (vs_unlikely(
				!vs_norm_squared_is_usable(norm_a) ||
				!vs_norm_squared_is_usable(norm_b)))
		return vs_distance_cosine_wide(pa, pb, dim);

	return vs_cosine_distance_from_similarity(
			dot / (sqrtf(norm_a) * sqrtf(norm_b)));
}

/*
 * Batch L2 distance with prefetching.
 */
VS_TARGET_AVX2 int
vs_distance_batch_l2_avx2(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances)
{
	if (vs_unlikely(
				query.dim != dim || query.data == NULL || vectors == NULL ||
				distances == NULL))
		return -1;

	const float *q = query.data;

	for (uint32_t v = 0; v < count; v++)
	{
		const float *vec = vectors + v * dim;

		if (v + VS_PREFETCH_DISTANCE < count)
			vs_prefetch_read(vectors + (v + VS_PREFETCH_DISTANCE) * dim);

		__m256 sum_vec = _mm256_setzero_ps();

		Dimension i = 0;
		for (; i + 8 <= dim; i += 8)
		{
			__m256 vq	= _mm256_loadu_ps(q + i);
			__m256 vv	= _mm256_loadu_ps(vec + i);
			__m256 diff = _mm256_sub_ps(vq, vv);
			sum_vec		= _mm256_fmadd_ps(diff, diff, sum_vec);
		}

		float sum = vs_horizontal_sum_avx2(sum_vec);

		for (; i < dim; i++)
		{
			float diff = q[i] - vec[i];
			sum += diff * diff;
		}

		distances[v] = sum;
	}

	return 0;
}

/*
 * Batch inner product with prefetching.
 */
VS_TARGET_AVX2 int
vs_distance_batch_ip_avx2(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances)
{
	if (vs_unlikely(
				query.dim != dim || query.data == NULL || vectors == NULL ||
				distances == NULL))
		return -1;

	const float *q = query.data;

	for (uint32_t v = 0; v < count; v++)
	{
		const float *vec = vectors + v * dim;

		if (v + VS_PREFETCH_DISTANCE < count)
			vs_prefetch_read(vectors + (v + VS_PREFETCH_DISTANCE) * dim);

		__m256 dot_vec = _mm256_setzero_ps();

		Dimension i = 0;
		for (; i + 8 <= dim; i += 8)
		{
			__m256 vq = _mm256_loadu_ps(q + i);
			__m256 vv = _mm256_loadu_ps(vec + i);
			dot_vec	  = _mm256_fmadd_ps(vq, vv, dot_vec);
		}

		float dot = vs_horizontal_sum_avx2(dot_vec);

		for (; i < dim; i++)
			dot += q[i] * vec[i];

		distances[v] = -dot;
	}

	return 0;
}

/*
 * Batch cosine distance with prefetching.
 */
VS_TARGET_AVX2 int
vs_distance_batch_cosine_avx2(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances)
{
	if (vs_unlikely(
				query.dim != dim || query.data == NULL || vectors == NULL ||
				distances == NULL))
		return -1;

	const float *q = query.data;

	/* Pre-compute query norm */
	__m256	  norm_q_vec = _mm256_setzero_ps();
	Dimension i			 = 0;
	for (; i + 8 <= dim; i += 8)
	{
		__m256 vq  = _mm256_loadu_ps(q + i);
		norm_q_vec = _mm256_fmadd_ps(vq, vq, norm_q_vec);
	}
	float norm_q = vs_horizontal_sum_avx2(norm_q_vec);
	for (; i < dim; i++)
		norm_q += q[i] * q[i];

	float sqrt_norm_q = sqrtf(norm_q);
	bool  wide_query  = !vs_norm_squared_is_usable(norm_q);

	for (uint32_t v = 0; v < count; v++)
	{
		const float *vec = vectors + v * dim;

		if (v + VS_PREFETCH_DISTANCE < count)
			vs_prefetch_read(vectors + (v + VS_PREFETCH_DISTANCE) * dim);

		__m256 dot_vec	  = _mm256_setzero_ps();
		__m256 norm_v_vec = _mm256_setzero_ps();

		i = 0;
		for (; i + 8 <= dim; i += 8)
		{
			__m256 vq  = _mm256_loadu_ps(q + i);
			__m256 vv  = _mm256_loadu_ps(vec + i);
			dot_vec	   = _mm256_fmadd_ps(vq, vv, dot_vec);
			norm_v_vec = _mm256_fmadd_ps(vv, vv, norm_v_vec);
		}

		float dot	 = vs_horizontal_sum_avx2(dot_vec);
		float norm_v = vs_horizontal_sum_avx2(norm_v_vec);

		for (; i < dim; i++)
		{
			dot += q[i] * vec[i];
			norm_v += vec[i] * vec[i];
		}

		if (vs_unlikely(wide_query || !vs_norm_squared_is_usable(norm_v)))
			distances[v] = vs_distance_cosine_wide(q, vec, dim);
		else
			distances[v] = vs_cosine_distance_from_similarity(
					dot / (sqrt_norm_q * sqrtf(norm_v)));
	}

	return 0;
}
