/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * rabitq_neon.c - ARM NEON optimized binary inner product for RaBitQ
 *
 * NEON processes 4 floats at a time. We expand each nibble (4 bits)
 * into 4 float masks for selective addition.
 */

#include "vs_config.h"

#ifdef VS_SIMD_FULL

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>
#include <math.h>
#include <string.h>

#include "algo/simd_utils.h"
#include "core/types.h"
#include "quant/rabitq.h"

/*
 * Lookup table for nibble to mask expansion.
 * Each entry contains 4 uint32_t masks (0x0 or 0xFFFFFFFF).
 * Index by nibble value (0-15), LSB-first ordering.
 */
static const uint32_t g_nibble_masks[16][4] = {
		{0x00000000, 0x00000000, 0x00000000, 0x00000000}, /* 0000 */
		{0xFFFFFFFF, 0x00000000, 0x00000000, 0x00000000}, /* 0001 */
		{0x00000000, 0xFFFFFFFF, 0x00000000, 0x00000000}, /* 0010 */
		{0xFFFFFFFF, 0xFFFFFFFF, 0x00000000, 0x00000000}, /* 0011 */
		{0x00000000, 0x00000000, 0xFFFFFFFF, 0x00000000}, /* 0100 */
		{0xFFFFFFFF, 0x00000000, 0xFFFFFFFF, 0x00000000}, /* 0101 */
		{0x00000000, 0xFFFFFFFF, 0xFFFFFFFF, 0x00000000}, /* 0110 */
		{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x00000000}, /* 0111 */
		{0x00000000, 0x00000000, 0x00000000, 0xFFFFFFFF}, /* 1000 */
		{0xFFFFFFFF, 0x00000000, 0x00000000, 0xFFFFFFFF}, /* 1001 */
		{0x00000000, 0xFFFFFFFF, 0x00000000, 0xFFFFFFFF}, /* 1010 */
		{0xFFFFFFFF, 0xFFFFFFFF, 0x00000000, 0xFFFFFFFF}, /* 1011 */
		{0x00000000, 0x00000000, 0xFFFFFFFF, 0xFFFFFFFF}, /* 1100 */
		{0xFFFFFFFF, 0x00000000, 0xFFFFFFFF, 0xFFFFFFFF}, /* 1101 */
		{0x00000000, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF}, /* 1110 */
		{0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF}, /* 1111 */
};

/*
 * Expand 4 bits to 4 float masks for NEON.
 *
 * Input: 4 bits (in low nibble, LSB-first: bit 0 -> float 0)
 * Output: uint32x4_t where each lane is either 0xFFFFFFFF or 0x0
 *
 * Uses a lookup table + vld1q_u32 for maximum portability.
 */
static inline uint32x4_t
expand_nibble_to_mask_neon(uint8_t nibble)
{
	return vld1q_u32(g_nibble_masks[nibble & 0x0F]);
}

/*
 * NEON sign extraction for RaBitQ encoding.
 *
 * Extracts sign bits (1 = positive, 0 = negative/zero) from transformed
 * vectors. NEON processes 4 floats at a time, so we process 8 floats
 * to produce one byte.
 */
void
vs_rabitq_extract_signs_neon(
		const float *transformed, uint8_t *bits, Dimension dim)
{
	float32x4_t zero = vdupq_n_f32(0.0f);

	/* Main loop: process 8 floats -> 1 byte at a time */
	Dimension i = 0;
	for (; i + 8 <= dim; i += 8)
	{
		/* Load 8 floats in two batches of 4 */
		float32x4_t t0 = vld1q_f32(transformed + i);
		float32x4_t t1 = vld1q_f32(transformed + i + 4);

		/* Compare > 0 (returns all 1s or all 0s per lane) */
		uint32x4_t cmp0 = vcgtq_f32(t0, zero);
		uint32x4_t cmp1 = vcgtq_f32(t1, zero);

		/* Extract sign bits: narrow to 16-bit, then 8-bit, then extract */
		/* Each comparison result is 0xFFFFFFFF or 0x00000000 */
		/* We need to extract the MSB of each 32-bit lane */
		uint16x4_t narrow0	= vshrn_n_u32(cmp0, 16);
		uint16x4_t narrow1	= vshrn_n_u32(cmp1, 16);
		uint16x8_t combined = vcombine_u16(narrow0, narrow1);
		uint8x8_t  narrow8	= vshrn_n_u16(combined, 8);

		/* Now we have 8 bytes, each 0xFF or 0x00 */
		/* Extract bits: lane 0 -> bit 0, lane 1 -> bit 1, etc. */
		uint8_t byte = 0;
		uint8_t tmp[8];
		vst1_u8(tmp, narrow8);
		for (int j = 0; j < 8; j++)
		{
			if (tmp[j])
				byte |= (1 << j);
		}
		bits[i / 8] = byte;
	}

	/* Handle tail elements */
	if (i < dim)
	{
		int		byte_idx = i / 8;
		uint8_t byte	 = 0;

		for (int bit_idx = 0; i < dim && bit_idx < 8; i++, bit_idx++)
		{
			if (transformed[i] > 0.0f)
				byte |= (1 << bit_idx);
		}
		bits[byte_idx] = byte;
	}
}

/*
 * NEON binary inner product implementation.
 *
 * Processes 4 floats at a time using masked addition.
 */
float
vs_rabitq_inner_product_neon(
		const float *transformed, const uint8_t *bits, Dimension dim)
{
	float32x4_t sum = vdupq_n_f32(0.0f);

	/* Main loop: process 8 floats (1 byte = 2 nibbles) at a time */
	Dimension i = 0;
	for (; i + 8 <= dim; i += 8)
	{
		uint8_t byte = bits[i / 8];

		/* Low nibble (bits for i+0..i+3, LSB-first) */
		uint8_t		low_nibble = byte & 0x0F;
		float32x4_t t0		   = vld1q_f32(transformed + i);
		uint32x4_t	mask0	   = expand_nibble_to_mask_neon(low_nibble);
		float32x4_t masked0	   = vreinterpretq_f32_u32(
				   vandq_u32(vreinterpretq_u32_f32(t0), mask0));
		sum = vaddq_f32(sum, masked0);

		/* High nibble (bits for i+4..i+7, LSB-first) */
		uint8_t		high_nibble = (byte >> 4) & 0x0F;
		float32x4_t t1			= vld1q_f32(transformed + i + 4);
		uint32x4_t	mask1		= expand_nibble_to_mask_neon(high_nibble);
		float32x4_t masked1		= vreinterpretq_f32_u32(
				vandq_u32(vreinterpretq_u32_f32(t1), mask1));
		sum = vaddq_f32(sum, masked1);
	}

	/* Process remaining 4 floats if any (LSB-first) */
	if (i + 4 <= dim)
	{
		uint8_t		byte   = bits[i / 8];
		uint8_t		nibble = (i % 8 == 0) ? byte & 0x0F : (byte >> 4) & 0x0F;
		float32x4_t t	   = vld1q_f32(transformed + i);
		uint32x4_t	mask   = expand_nibble_to_mask_neon(nibble);
		float32x4_t masked = vreinterpretq_f32_u32(
				vandq_u32(vreinterpretq_u32_f32(t), mask));
		sum = vaddq_f32(sum, masked);
		i += 4;
	}

	/* Horizontal sum */
	float result = vs_horizontal_sum_neon(sum);

	/* Scalar tail (LSB-first) */
	for (; i < dim; i++)
	{
		int byte_idx = i / 8;
		int bit_idx	 = i % 8;
		int bit		 = (bits[byte_idx] >> bit_idx) & 1;
		if (bit)
			result += transformed[i];
	}

	return result;
}

/*
 * NEON multi-candidate vertical inner product.
 *
 * Processes 4 candidates per dimension chunk using nibble lookup.
 * Each iteration loads 4 floats from transformed[], then for each
 * of 4 candidates: expand nibble to mask, masked-and-add.
 *
 * Tail candidates (count % 4) use the single-candidate kernel.
 */
void
vs_rabitq_inner_product_multi_neon(
		const float	  *transformed,
		const uint8_t *bits,
		uint32_t	   stride,
		Dimension	   dim,
		uint32_t	   count,
		float		  *results)
{
	uint32_t groups = count / 4;
	uint32_t tail	= count % 4;

	for (uint32_t g = 0; g < groups; g++)
	{
		uint32_t base = g * 4;

		const uint8_t *b0 = bits + (size_t)base * stride;
		const uint8_t *b1 = bits + (size_t)(base + 1) * stride;
		const uint8_t *b2 = bits + (size_t)(base + 2) * stride;
		const uint8_t *b3 = bits + (size_t)(base + 3) * stride;

		float32x4_t sum0 = vdupq_n_f32(0.0f);
		float32x4_t sum1 = vdupq_n_f32(0.0f);
		float32x4_t sum2 = vdupq_n_f32(0.0f);
		float32x4_t sum3 = vdupq_n_f32(0.0f);

		/* Main loop: process 8 floats (1 byte = 2 nibbles) */
		Dimension i = 0;
		for (; i + 8 <= dim; i += 8)
		{
			uint32_t bi = i / 8;

			/* Low nibble (floats i+0..i+3) */
			float32x4_t t0 = vld1q_f32(transformed + i);

			uint32x4_t m0 = expand_nibble_to_mask_neon(b0[bi] & 0x0F);
			uint32x4_t m1 = expand_nibble_to_mask_neon(b1[bi] & 0x0F);
			uint32x4_t m2 = expand_nibble_to_mask_neon(b2[bi] & 0x0F);
			uint32x4_t m3 = expand_nibble_to_mask_neon(b3[bi] & 0x0F);

			sum0 = vaddq_f32(
					sum0,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t0), m0)));
			sum1 = vaddq_f32(
					sum1,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t0), m1)));
			sum2 = vaddq_f32(
					sum2,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t0), m2)));
			sum3 = vaddq_f32(
					sum3,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t0), m3)));

			/* High nibble (floats i+4..i+7) */
			float32x4_t t1 = vld1q_f32(transformed + i + 4);

			m0 = expand_nibble_to_mask_neon((b0[bi] >> 4) & 0x0F);
			m1 = expand_nibble_to_mask_neon((b1[bi] >> 4) & 0x0F);
			m2 = expand_nibble_to_mask_neon((b2[bi] >> 4) & 0x0F);
			m3 = expand_nibble_to_mask_neon((b3[bi] >> 4) & 0x0F);

			sum0 = vaddq_f32(
					sum0,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t1), m0)));
			sum1 = vaddq_f32(
					sum1,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t1), m1)));
			sum2 = vaddq_f32(
					sum2,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t1), m2)));
			sum3 = vaddq_f32(
					sum3,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t1), m3)));
		}

		/* Process remaining 4 floats if any */
		if (i + 4 <= dim)
		{
			uint8_t by0 = b0[i / 8], by1 = b1[i / 8];
			uint8_t by2 = b2[i / 8], by3 = b3[i / 8];

			uint8_t shift = (i % 8 == 0) ? 0 : 4;

			float32x4_t t = vld1q_f32(transformed + i);

			uint32x4_t m0 = expand_nibble_to_mask_neon((by0 >> shift) & 0x0F);
			uint32x4_t m1 = expand_nibble_to_mask_neon((by1 >> shift) & 0x0F);
			uint32x4_t m2 = expand_nibble_to_mask_neon((by2 >> shift) & 0x0F);
			uint32x4_t m3 = expand_nibble_to_mask_neon((by3 >> shift) & 0x0F);

			sum0 = vaddq_f32(
					sum0,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t), m0)));
			sum1 = vaddq_f32(
					sum1,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t), m1)));
			sum2 = vaddq_f32(
					sum2,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t), m2)));
			sum3 = vaddq_f32(
					sum3,
					vreinterpretq_f32_u32(
							vandq_u32(vreinterpretq_u32_f32(t), m3)));
			i += 4;
		}

		results[base + 0] = vs_horizontal_sum_neon(sum0);
		results[base + 1] = vs_horizontal_sum_neon(sum1);
		results[base + 2] = vs_horizontal_sum_neon(sum2);
		results[base + 3] = vs_horizontal_sum_neon(sum3);

		/* Scalar tail for remaining dimensions */
		for (; i < dim; i++)
		{
			int byte_idx = i / 8;
			int bit_idx	 = i % 8;

			if ((b0[byte_idx] >> bit_idx) & 1)
				results[base + 0] += transformed[i];
			if ((b1[byte_idx] >> bit_idx) & 1)
				results[base + 1] += transformed[i];
			if ((b2[byte_idx] >> bit_idx) & 1)
				results[base + 2] += transformed[i];
			if ((b3[byte_idx] >> bit_idx) & 1)
				results[base + 3] += transformed[i];
		}
	}

	/* Handle remaining candidates with single-candidate kernel */
	for (uint32_t i = groups * 4; i < groups * 4 + tail; i++)
	{
		results[i] = vs_rabitq_inner_product_neon(
				transformed, bits + (size_t)i * stride, dim);
	}
}

/*
 * Quantize the query to VS_RABITQ_SLICE_BITS bits per dimension and lay its
 * bit planes out for vs_rabitq_inner_product_multi_sliced_neon.
 */
void
vs_rabitq_slice_query_neon(
		const float *transformed,
		Dimension	 dim,
		uint8_t		*planes,
		float		*lo_out,
		float		*delta_out)
{
	const uint32_t levels = (1u << VS_RABITQ_SLICE_BITS) - 1;
	Dimension	   i	  = 0;
	float		   lo	  = transformed[0];
	float		   hi	  = transformed[0];

	if (dim >= 4)
	{
		float32x4_t vlo = vld1q_f32(transformed);
		float32x4_t vhi = vlo;

		for (i = 4; i + 4 <= dim; i += 4)
		{
			float32x4_t t = vld1q_f32(transformed + i);
			vlo			  = vminq_f32(vlo, t);
			vhi			  = vmaxq_f32(vhi, t);
		}
		lo = vminvq_f32(vlo);
		hi = vmaxvq_f32(vhi);
	}
	for (; i < dim; i++)
	{
		if (transformed[i] < lo)
			lo = transformed[i];
		if (transformed[i] > hi)
			hi = transformed[i];
	}

	float delta = (hi - lo) / (float)levels;
	float inv	= delta > 0.0f ? 1.0f / delta : 0.0f;

	*lo_out	   = lo;
	*delta_out = delta;

	memset(planes, 0, VS_RABITQ_SLICE_PLANES_BYTES(dim));

	static const uint8_t bit_weights[16] =
			{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
	const uint8x16_t  weights = vld1q_u8(bit_weights);
	const float32x4_t vlo4	  = vdupq_n_f32(lo);
	const float32x4_t vinv	  = vdupq_n_f32(inv);
	const uint32x4_t  vmax	  = vdupq_n_u32(levels);

	/* 16 dimensions give two bytes of every plane. */
	for (i = 0; i + 16 <= dim; i += 16)
	{
		uint16x4_t n[4];

		for (int k = 0; k < 4; k++)
		{
			float32x4_t t = vld1q_f32(transformed + i + 4 * k);
			uint32x4_t	u = vcvtnq_u32_f32(vmulq_f32(vsubq_f32(t, vlo4), vinv));

			n[k] = vmovn_u32(vminq_u32(u, vmax));
		}

		uint8x16_t u8 = vcombine_u8(
				vmovn_u16(vcombine_u16(n[0], n[1])),
				vmovn_u16(vcombine_u16(n[2], n[3])));
		uint32_t byte  = i / 8;
		uint8_t *chunk = planes + (size_t)(byte / 16) * 16 * VS_RABITQ_SLICE_BITS;

		for (int b = 0; b < VS_RABITQ_SLICE_BITS; b++)
		{
			uint8x16_t set =
					vandq_u8(vtstq_u8(u8, vdupq_n_u8((uint8_t)(1u << b))), weights);

			chunk[b * 16 + byte % 16]	  = vaddv_u8(vget_low_u8(set));
			chunk[b * 16 + byte % 16 + 1] = vaddv_u8(vget_high_u8(set));
		}
	}

	for (; i < dim; i++)
	{
		float	 q = (transformed[i] - lo) * inv;
		uint32_t u = (uint32_t)lrintf(q);

		if (u > levels)
			u = levels;

		uint32_t byte  = i / 8;
		uint8_t *chunk = planes + (size_t)(byte / 16) * 16 * VS_RABITQ_SLICE_BITS;

		for (int b = 0; b < VS_RABITQ_SLICE_BITS; b++)
			if (u & (1u << b))
				chunk[b * 16 + byte % 16] |= (uint8_t)(1u << (i % 8));
	}
}

/*
 * NEON bit-sliced multi-candidate inner product. Each 16-byte chunk of a
 * code is ANDed with the query's four bit planes; the per-byte popcounts,
 * weighted by plane, stay below 256 and widen into 16-bit lanes.
 */
void
vs_rabitq_inner_product_multi_sliced_neon(
		const uint8_t *planes,
		float		   lo,
		float		   delta,
		const uint8_t *bits,
		uint32_t	   stride,
		Dimension	   dim,
		uint32_t	   count,
		float		  *results)
{
	_Static_assert(VS_RABITQ_SLICE_BITS == 4, "kernel is written for 4 planes");

	uint32_t bytes	= VS_RABITQ_BYTES(dim);
	uint32_t chunks = bytes / 16;

	for (uint32_t e = 0; e < count; e++)
	{
		const uint8_t *x		= bits + (size_t)e * stride;
		uint16x8_t	   weighted = vdupq_n_u16(0);
		uint16x8_t	   ones		= vdupq_n_u16(0);

		for (uint32_t c = 0; c < chunks; c++)
		{
			const uint8_t *p  = planes + (size_t)c * 64;
			uint8x16_t	   v  = vld1q_u8(x + (size_t)c * 16);
			uint8x16_t	   c0 = vcntq_u8(vandq_u8(v, vld1q_u8(p)));
			uint8x16_t	   c1 = vcntq_u8(vandq_u8(v, vld1q_u8(p + 16)));
			uint8x16_t	   c2 = vcntq_u8(vandq_u8(v, vld1q_u8(p + 32)));
			uint8x16_t	   c3 = vcntq_u8(vandq_u8(v, vld1q_u8(p + 48)));
			uint8x16_t	   lo2 = vaddq_u8(c0, vshlq_n_u8(c1, 1));
			uint8x16_t	   hi2 = vaddq_u8(vshlq_n_u8(c2, 2), vshlq_n_u8(c3, 3));

			weighted = vpadalq_u8(weighted, vaddq_u8(lo2, hi2));
			ones	 = vpadalq_u8(ones, vcntq_u8(v));
		}

		uint32_t wsum = vaddlvq_u16(weighted);
		uint32_t pop  = vaddlvq_u16(ones);

		for (uint32_t i = chunks * 16; i < bytes; i++)
		{
			const uint8_t *p = planes + (size_t)chunks * 64 + (i % 16);
			uint8_t		   v = x[i];

			pop += (uint32_t)__builtin_popcount(v);
			for (int b = 0; b < VS_RABITQ_SLICE_BITS; b++)
				wsum += (uint32_t)__builtin_popcount(v & p[b * 16]) << b;
		}

		results[e] = lo * (float)pop + delta * (float)wsum;
	}
}

#endif /* aarch64 */

#endif /* VS_SIMD_FULL */
