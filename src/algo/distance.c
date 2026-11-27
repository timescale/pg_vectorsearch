/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * distance.c - Distance computation with SIMD dispatch
 *
 * Implements runtime CPU detection and function pointer dispatch for
 * optimal SIMD implementations, with compiler-vectorized fallback.
 *
 * SIMD modes (set via meson -Dsimd=):
 * - full:     Hand-optimized SIMD with compiler-vectorized fallback (default)
 * - compiler: Compiler-vectorized only (target_clones for ISA selection)
 * - none:     Truly scalar (no vectorization, for debugging/baseline)
 */

/* Include generated config first for SIMD mode defines */
#include "vs_config.h"

#include <math.h>
#include <stddef.h>

#include "algo/distance.h"
#include "algo/simd_utils.h"
#include "algo/vecops.h"
#include "core/platform.h"

/*
 * Forward declarations for hand-optimized SIMD implementations.
 * These are only available when VS_SIMD_FULL is defined (simd=full mode).
 */

#ifdef VS_SIMD_FULL

#if defined(__x86_64__) || defined(_M_X64)
/* AVX-512 implementations (x86-64 only) */
Distance vs_distance_l2_avx512(Vec32Ref a, Vec32Ref b);
Distance vs_distance_ip_avx512(Vec32Ref a, Vec32Ref b);
Distance vs_distance_cosine_avx512(Vec32Ref a, Vec32Ref b);

int vs_distance_batch_l2_avx512(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
int vs_distance_batch_ip_avx512(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
int vs_distance_batch_cosine_avx512(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);

/* AVX2 implementations (x86-64 only) */
Distance vs_distance_l2_avx2(Vec32Ref a, Vec32Ref b);
Distance vs_distance_ip_avx2(Vec32Ref a, Vec32Ref b);
Distance vs_distance_cosine_avx2(Vec32Ref a, Vec32Ref b);

int vs_distance_batch_l2_avx2(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
int vs_distance_batch_ip_avx2(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
int vs_distance_batch_cosine_avx2(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
/* NEON implementations (ARM only) */
Distance vs_distance_l2_neon(Vec32Ref a, Vec32Ref b);
Distance vs_distance_ip_neon(Vec32Ref a, Vec32Ref b);
Distance vs_distance_cosine_neon(Vec32Ref a, Vec32Ref b);

int vs_distance_batch_l2_neon(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
int vs_distance_batch_ip_neon(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
int vs_distance_batch_cosine_neon(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances);
#endif

#endif /* VS_SIMD_FULL */

/*
 * Compiler-Vectorized Implementations
 *
 * These use target_clones to generate multiple versions for different ISAs.
 * The dynamic linker selects the best version at load time.
 *
 * These serve as:
 * 1. Fallback when hand-optimized SIMD isn't available for the CPU
 * 2. The only implementation when simd=compiler
 * 3. Reference for comparing hand-optimized vs compiler-generated code
 */

/*
 * L2 and IP distance use vecops for the core computation.
 * This reduces code duplication and ensures consistent SIMD optimization.
 */

Distance
vs_distance_l2_compiler(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(
				a.dim != b.dim || a.dim == 0 || a.data == NULL ||
				b.data == NULL))
		return -1.0f;

	return vs_l2_distance_squared(a.data, b.data, a.dim);
}

Distance
vs_distance_ip_compiler(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(
				a.dim != b.dim || a.dim == 0 || a.data == NULL ||
				b.data == NULL))
		return -1.0f;

	return -vs_dot_product(a.data, b.data, a.dim);
}

/* Sums a cosine distance is made of, in a loop the compiler vectorizes. */
VS_TARGET_CLONES static void
compiler_cosine_sums(
		int			 dim,
		const float *pa,
		const float *pb,
		float		*out_dot,
		float		*out_norm_a,
		float		*out_norm_b)
{
	float dot	 = 0.0f;
	float norm_a = 0.0f;
	float norm_b = 0.0f;

	for (int i = 0; i < dim; i++)
	{
		dot += pa[i] * pb[i];
		norm_a += pa[i] * pa[i];
		norm_b += pb[i] * pb[i];
	}

	*out_dot	= dot;
	*out_norm_a = norm_a;
	*out_norm_b = norm_b;
}

Distance
vs_distance_cosine_wide(const float *a, const float *b, Dimension dim)
{
	double dot	  = 0.0;
	double norm_a = 0.0;
	double norm_b = 0.0;

	for (Dimension i = 0; i < dim; i++)
	{
		dot += (double)a[i] * (double)b[i];
		norm_a += (double)a[i] * (double)a[i];
		norm_b += (double)b[i] * (double)b[i];
	}

	/* A double sum of float squares is zero only for an all-zero vector */
	if (norm_a == 0.0 || norm_b == 0.0)
		return NAN;

	return vs_cosine_distance_from_similarity_wide(
			dot / (sqrt(norm_a) * sqrt(norm_b)));
}

static inline Distance
compiler_cosine_distance(const float *a, const float *b, Dimension dim)
{
	float dot;
	float norm_a;
	float norm_b;
	compiler_cosine_sums((int)dim, a, b, &dot, &norm_a, &norm_b);

	if (vs_unlikely(
				!vs_norm_squared_is_usable(norm_a) ||
				!vs_norm_squared_is_usable(norm_b)))
		return vs_distance_cosine_wide(a, b, dim);

	return vs_cosine_distance_from_similarity_wide(
			(double)dot / sqrt((double)norm_a * (double)norm_b));
}

Distance
vs_distance_cosine_compiler(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(
				a.dim != b.dim || a.dim == 0 || a.data == NULL ||
				b.data == NULL))
		return -1.0f;

	return compiler_cosine_distance(a.data, b.data, a.dim);
}

/*
 * Compiler-Vectorized Batch Implementations
 *
 * Dedicated batch functions that avoid function call overhead in the inner
 * loop.
 */

int
vs_distance_batch_l2_compiler(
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

	for (uint32_t i = 0; i < count; i++)
	{
		distances[i] = vs_l2_distance_squared(q, vectors + i * dim, dim);
	}

	return 0;
}

int
vs_distance_batch_ip_compiler(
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

	for (uint32_t i = 0; i < count; i++)
	{
		distances[i] = -vs_dot_product(q, vectors + i * dim, dim);
	}

	return 0;
}

int
vs_distance_batch_cosine_compiler(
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

	for (uint32_t i = 0; i < count; i++)
		distances[i] = compiler_cosine_distance(q, vectors + i * dim, dim);

	return 0;
}

/*
 * Function Pointer Dispatch
 *
 * Global function pointers are initialized once at startup based on detected
 * CPU capabilities. After initialization, dispatch has zero overhead (direct
 * function pointer call).
 */

/* Single-pair function pointers */
typedef Distance (*DistanceFn)(Vec32Ref, Vec32Ref);
static DistanceFn g_distance_l2_fn	   = NULL;
static DistanceFn g_distance_ip_fn	   = NULL;
static DistanceFn g_distance_cosine_fn = NULL;

/* Batch function pointers */
typedef int (*BatchDistanceFn)(
		Vec32Ref, const float *, uint32_t, Dimension, Distance *);
static BatchDistanceFn g_batch_l2_fn	 = NULL;
static BatchDistanceFn g_batch_ip_fn	 = NULL;
static BatchDistanceFn g_batch_cosine_fn = NULL;

/* Implementation name and initialization flag */
static const char	*g_impl_name   = NULL;
static _Atomic(bool) g_initialized = false;

void
vs_distance_force_reinit(void)
{
	g_initialized		 = false;
	g_distance_l2_fn	 = NULL;
	g_distance_ip_fn	 = NULL;
	g_distance_cosine_fn = NULL;
	g_batch_l2_fn		 = NULL;
	g_batch_ip_fn		 = NULL;
	g_batch_cosine_fn	 = NULL;
	g_impl_name			 = NULL;
}

int
vs_distance_init(void)
{
	/* Double-checked locking pattern for thread-safe lazy init */
	if (g_initialized)
		return 0;

#ifdef VS_SIMD_FULL
	/* Full mode: prefer hand-optimized, fall back to compiler-vectorized */
	SimdCapability caps = vs_detect_simd();

#if defined(__x86_64__) || defined(_M_X64)
	if ((caps & VS_SIMD_AVX512_DQ) == VS_SIMD_AVX512_DQ)
	{
		g_distance_l2_fn	 = vs_distance_l2_avx512;
		g_distance_ip_fn	 = vs_distance_ip_avx512;
		g_distance_cosine_fn = vs_distance_cosine_avx512;
		g_batch_l2_fn		 = vs_distance_batch_l2_avx512;
		g_batch_ip_fn		 = vs_distance_batch_ip_avx512;
		g_batch_cosine_fn	 = vs_distance_batch_cosine_avx512;
		g_impl_name			 = "avx512";
	}
	else if (caps & SIMD_AVX2)
	{
		g_distance_l2_fn	 = vs_distance_l2_avx2;
		g_distance_ip_fn	 = vs_distance_ip_avx2;
		g_distance_cosine_fn = vs_distance_cosine_avx2;
		g_batch_l2_fn		 = vs_distance_batch_l2_avx2;
		g_batch_ip_fn		 = vs_distance_batch_ip_avx2;
		g_batch_cosine_fn	 = vs_distance_batch_cosine_avx2;
		g_impl_name			 = "avx2";
	}
	else
	{
		g_distance_l2_fn	 = vs_distance_l2_compiler;
		g_distance_ip_fn	 = vs_distance_ip_compiler;
		g_distance_cosine_fn = vs_distance_cosine_compiler;
		g_batch_l2_fn		 = vs_distance_batch_l2_compiler;
		g_batch_ip_fn		 = vs_distance_batch_ip_compiler;
		g_batch_cosine_fn	 = vs_distance_batch_cosine_compiler;
		g_impl_name			 = "compiler";
	}
#elif defined(__aarch64__) || defined(_M_ARM64)
	if (caps & SIMD_NEON)
	{
		g_distance_l2_fn	 = vs_distance_l2_neon;
		g_distance_ip_fn	 = vs_distance_ip_neon;
		g_distance_cosine_fn = vs_distance_cosine_neon;
		g_batch_l2_fn		 = vs_distance_batch_l2_neon;
		g_batch_ip_fn		 = vs_distance_batch_ip_neon;
		g_batch_cosine_fn	 = vs_distance_batch_cosine_neon;
		g_impl_name			 = "neon";
	}
	else
	{
		g_distance_l2_fn	 = vs_distance_l2_compiler;
		g_distance_ip_fn	 = vs_distance_ip_compiler;
		g_distance_cosine_fn = vs_distance_cosine_compiler;
		g_batch_l2_fn		 = vs_distance_batch_l2_compiler;
		g_batch_ip_fn		 = vs_distance_batch_ip_compiler;
		g_batch_cosine_fn	 = vs_distance_batch_cosine_compiler;
		g_impl_name			 = "compiler";
	}
#else
	/* No hand-optimized kernels for this architecture: use the
	 * compiler-vectorized ones regardless of what the CPU offers. */
	(void)caps;
	g_distance_l2_fn	 = vs_distance_l2_compiler;
	g_distance_ip_fn	 = vs_distance_ip_compiler;
	g_distance_cosine_fn = vs_distance_cosine_compiler;
	g_batch_l2_fn		 = vs_distance_batch_l2_compiler;
	g_batch_ip_fn		 = vs_distance_batch_ip_compiler;
	g_batch_cosine_fn	 = vs_distance_batch_cosine_compiler;
	g_impl_name			 = "compiler";
#endif

#elif defined(VS_SIMD_NONE)
	/* None mode: truly scalar (no vectorization) */
	g_distance_l2_fn	 = vs_distance_l2_compiler;
	g_distance_ip_fn	 = vs_distance_ip_compiler;
	g_distance_cosine_fn = vs_distance_cosine_compiler;
	g_batch_l2_fn		 = vs_distance_batch_l2_compiler;
	g_batch_ip_fn		 = vs_distance_batch_ip_compiler;
	g_batch_cosine_fn	 = vs_distance_batch_cosine_compiler;
	g_impl_name			 = "none";

#else
	/* Compiler mode (simd=compiler): use target_clones for ISA selection */
	g_distance_l2_fn	 = vs_distance_l2_compiler;
	g_distance_ip_fn	 = vs_distance_ip_compiler;
	g_distance_cosine_fn = vs_distance_cosine_compiler;
	g_batch_l2_fn		 = vs_distance_batch_l2_compiler;
	g_batch_ip_fn		 = vs_distance_batch_ip_compiler;
	g_batch_cosine_fn	 = vs_distance_batch_cosine_compiler;
	g_impl_name			 = "compiler";
#endif

	g_initialized = true;
	return 0;
}

/*
 * Public API - Single-Pair Distance Functions
 *
 * Use IFUNC (indirect function) for zero-overhead dispatch when available.
 * Falls back to manual dispatch for testing or non-GNU toolchains.
 *
 * IFUNC is only used in simd=full mode where we need runtime dispatch.
 * In simd=compiler mode, target_clones handles ISA selection directly.
 */

/*
 * Use IFUNC only when:
 * - simd=full mode (VS_SIMD_FULL)
 * - not explicitly disabled (VS_DISABLE_IFUNC)
 * - not a sanitizer build (VS_SANITIZER) - resolver runs before sanitizer
 * init
 * - not a coverage build (VS_COVERAGE) - resolver code skews coverage stats
 * - supported platform (x86-64 or AArch64 with GCC)
 */
#if defined(VS_SIMD_FULL) && defined(__GNUC__) &&               \
		!defined(VS_DISABLE_IFUNC) && !defined(VS_SANITIZER) && \
		!defined(VS_COVERAGE) &&                                \
		(defined(__x86_64__) || defined(__aarch64__))
#define USE_IFUNC 1
#else
#define USE_IFUNC 0
#endif

#if USE_IFUNC

/* The ifunc attributes below refer to these resolvers by name. */

static __attribute__((used))
Distance (*resolve_distance_l2(void))(Vec32Ref, Vec32Ref)
{
	SimdCapability caps = vs_detect_simd();

#if defined(__x86_64__) || defined(_M_X64)
	if ((caps & VS_SIMD_AVX512_DQ) == VS_SIMD_AVX512_DQ)
		return vs_distance_l2_avx512;
	else if (caps & SIMD_AVX2)
		return vs_distance_l2_avx2;
#elif defined(__aarch64__) || defined(_M_ARM64)
	if (caps & SIMD_NEON)
		return vs_distance_l2_neon;
#endif

	return vs_distance_l2_compiler;
}

static __attribute__((used))
Distance (*resolve_distance_ip(void))(Vec32Ref, Vec32Ref)
{
	SimdCapability caps = vs_detect_simd();

#if defined(__x86_64__) || defined(_M_X64)
	if ((caps & VS_SIMD_AVX512_DQ) == VS_SIMD_AVX512_DQ)
		return vs_distance_ip_avx512;
	else if (caps & SIMD_AVX2)
		return vs_distance_ip_avx2;
#elif defined(__aarch64__) || defined(_M_ARM64)
	if (caps & SIMD_NEON)
		return vs_distance_ip_neon;
#endif

	return vs_distance_ip_compiler;
}

static __attribute__((used))
Distance (*resolve_distance_cosine(void))(Vec32Ref, Vec32Ref)
{
	SimdCapability caps = vs_detect_simd();

#if defined(__x86_64__) || defined(_M_X64)
	if ((caps & VS_SIMD_AVX512_DQ) == VS_SIMD_AVX512_DQ)
		return vs_distance_cosine_avx512;
	else if (caps & SIMD_AVX2)
		return vs_distance_cosine_avx2;
#elif defined(__aarch64__) || defined(_M_ARM64)
	if (caps & SIMD_NEON)
		return vs_distance_cosine_neon;
#endif

	return vs_distance_cosine_compiler;
}

/* Public API with IFUNC attribute */

Distance vs_distance_l2(Vec32Ref a, Vec32Ref b)
		__attribute__((ifunc("resolve_distance_l2")));

Distance vs_distance_ip(Vec32Ref a, Vec32Ref b)
		__attribute__((ifunc("resolve_distance_ip")));

Distance vs_distance_cosine(Vec32Ref a, Vec32Ref b)
		__attribute__((ifunc("resolve_distance_cosine")));

#else

/* Fallback: manual dispatch (for testing or non-GNU toolchains) */

Distance
vs_distance_l2(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(!g_initialized))
		vs_distance_init();
	return g_distance_l2_fn(a, b);
}

Distance
vs_distance_ip(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(!g_initialized))
		vs_distance_init();
	return g_distance_ip_fn(a, b);
}

Distance
vs_distance_cosine(Vec32Ref a, Vec32Ref b)
{
	if (vs_unlikely(!g_initialized))
		vs_distance_init();
	return g_distance_cosine_fn(a, b);
}

#endif /* USE_IFUNC */

Distance
vs_distance(Vec32Ref a, Vec32Ref b, DistanceMetric metric)
{
	switch (metric)
	{
	case DISTANCE_L2:
		return vs_distance_l2(a, b);
	case DISTANCE_INNER_PRODUCT:
		return vs_distance_ip(a, b);
	case DISTANCE_COSINE:
		return vs_distance_cosine(a, b);
	default:
		return -1.0f;
	}
}

/*
 * Public API - Batch Distance Functions
 */

int
vs_distance_batch_l2(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances)
{
	if (vs_unlikely(!g_initialized))
		vs_distance_init();

	if (vs_unlikely(
				query.dim != dim || query.data == NULL || vectors == NULL ||
				distances == NULL))
		return -1;

	/* Use SIMD batch implementation if available */
	if (g_batch_l2_fn != NULL)
		return g_batch_l2_fn(query, vectors, count, dim, distances);

	/* Fallback: loop over single-pair function */
	for (uint32_t i = 0; i < count; i++)
	{
		Vec32Ref vec = {.data = vectors + i * dim, .dim = dim};
		distances[i] = vs_distance_l2(query, vec);
	}

	return 0;
}

int
vs_distance_batch_ip(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances)
{
	if (vs_unlikely(!g_initialized))
		vs_distance_init();

	if (vs_unlikely(
				query.dim != dim || query.data == NULL || vectors == NULL ||
				distances == NULL))
		return -1;

	if (g_batch_ip_fn != NULL)
		return g_batch_ip_fn(query, vectors, count, dim, distances);

	for (uint32_t i = 0; i < count; i++)
	{
		Vec32Ref vec = {.data = vectors + i * dim, .dim = dim};
		distances[i] = vs_distance_ip(query, vec);
	}

	return 0;
}

int
vs_distance_batch_cosine(
		Vec32Ref	 query,
		const float *vectors,
		uint32_t	 count,
		Dimension	 dim,
		Distance	*distances)
{
	if (vs_unlikely(!g_initialized))
		vs_distance_init();

	if (vs_unlikely(
				query.dim != dim || query.data == NULL || vectors == NULL ||
				distances == NULL))
		return -1;

	if (g_batch_cosine_fn != NULL)
		return g_batch_cosine_fn(query, vectors, count, dim, distances);

	for (uint32_t i = 0; i < count; i++)
	{
		Vec32Ref vec = {.data = vectors + i * dim, .dim = dim};
		distances[i] = vs_distance_cosine(query, vec);
	}

	return 0;
}

const char *
vs_distance_impl_name(void)
{
	if (vs_unlikely(!g_initialized))
		vs_distance_init();
	return g_impl_name;
}
