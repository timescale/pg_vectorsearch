/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * fastscan_neon.c - ARM NEON table-lookup accumulate kernel
 *
 * NEON has 128-bit vectors and VQTBL1Q for 16-byte table lookups.
 * Each iteration processes one 16-byte code block (one subquantizer)
 * + one 16-byte LUT block, mapping directly to the fastscan layout
 * without cross-lane reductions.
 *
 * Layout mapping after VTBL + even/odd byte accumulation:
 *   accu0 (u16x8) = total IP for vectors 0..7
 *   accu1 (u16x8) = total IP for vectors 8..15
 *   accu2 (u16x8) = total IP for vectors 16..23
 *   accu3 (u16x8) = total IP for vectors 24..31
 *
 * This follows from kPerm0 = {0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15}:
 *   byte[2i]  of res_lo is for vector kPerm0[2i]   = i      (i in 0..7)
 *   byte[2i+1] of res_lo is for vector kPerm0[2i+1] = i + 8
 *   byte[2i]  of res_hi is for vector kPerm0[2i]+16 = i + 16
 *   byte[2i+1] of res_hi is for vector kPerm0[2i+1]+16 = i + 24
 */

#include "vs_config.h"

#ifdef VS_SIMD_FULL

#if defined(__aarch64__) || defined(_M_ARM64)

#include <arm_neon.h>
#include <stdint.h>
#include <string.h>

#include "core/platform.h"
#include "quant/fastscan.h"

/* Accumulate one VQTBL1 result into even/odd byte accumulators.
 * a_even += res (as u16, low byte of each lane = byte[2i])
 * a_odd  += res >> 8 (as u16, low byte = byte[2i+1]) */
#ifndef VS_FASTSCAN_PREFETCH_AHEAD
#define VS_FASTSCAN_PREFETCH_AHEAD 512
#endif

#define ACCUM_RES(res, a_even, a_odd)                             \
	do                                                            \
	{                                                             \
		uint16x8_t r16_ = vreinterpretq_u16_u8(res);              \
		a_even			= vaddq_u16(a_even, r16_);                \
		a_odd			= vaddq_u16(a_odd, vshrq_n_u16(r16_, 8)); \
	} while (0)

void
vs_fastscan_accumulate_neon(
		const uint8_t *codes,
		const uint8_t *lut,
		uint16_t	  *accum,
		Dimension	   dim)
{
	uint32_t code_length = VS_FASTSCAN_GROUP_BYTES(dim);

	const uint8x16_t lo_mask = vdupq_n_u8(0x0F);

	_Static_assert(4 * VS_FASTSCAN_LUT_MAX <= UINT8_MAX,
				   "four table entries must fit a byte");

	uint16x8_t accu0 = vdupq_n_u16(0);
	uint16x8_t accu1 = vdupq_n_u16(0);
	uint16x8_t accu2 = vdupq_n_u16(0);
	uint16x8_t accu3 = vdupq_n_u16(0);

	/* code_length is a multiple of 32: a column (8 dims) is two 16-byte
	 * subquantizer blocks. Two columns' four entries per vector are added
	 * as bytes, then widened once. */
	uint32_t i = 0;

	for (; i + 64 <= code_length; i += 64)
	{
		__builtin_prefetch(codes + i + VS_FASTSCAN_PREFETCH_AHEAD, 0, 3);

		uint8x16_t c0 = vld1q_u8(codes + i);
		uint8x16_t c1 = vld1q_u8(codes + i + 16);
		uint8x16_t c2 = vld1q_u8(codes + i + 32);
		uint8x16_t c3 = vld1q_u8(codes + i + 48);
		uint8x16_t t0 = vld1q_u8(lut + i);
		uint8x16_t t1 = vld1q_u8(lut + i + 16);
		uint8x16_t t2 = vld1q_u8(lut + i + 32);
		uint8x16_t t3 = vld1q_u8(lut + i + 48);

		uint8x16_t lo = vaddq_u8(
				vaddq_u8(vqtbl1q_u8(t0, vandq_u8(c0, lo_mask)),
						 vqtbl1q_u8(t1, vandq_u8(c1, lo_mask))),
				vaddq_u8(vqtbl1q_u8(t2, vandq_u8(c2, lo_mask)),
						 vqtbl1q_u8(t3, vandq_u8(c3, lo_mask))));
		uint8x16_t hi = vaddq_u8(
				vaddq_u8(vqtbl1q_u8(t0, vshrq_n_u8(c0, 4)),
						 vqtbl1q_u8(t1, vshrq_n_u8(c1, 4))),
				vaddq_u8(vqtbl1q_u8(t2, vshrq_n_u8(c2, 4)),
						 vqtbl1q_u8(t3, vshrq_n_u8(c3, 4))));

		ACCUM_RES(lo, accu0, accu1);
		ACCUM_RES(hi, accu2, accu3);
	}

	if (i < code_length)
	{
		uint8x16_t c0 = vld1q_u8(codes + i);
		uint8x16_t c1 = vld1q_u8(codes + i + 16);
		uint8x16_t t0 = vld1q_u8(lut + i);
		uint8x16_t t1 = vld1q_u8(lut + i + 16);

		uint8x16_t lo = vaddq_u8(vqtbl1q_u8(t0, vandq_u8(c0, lo_mask)),
								 vqtbl1q_u8(t1, vandq_u8(c1, lo_mask)));
		uint8x16_t hi = vaddq_u8(vqtbl1q_u8(t0, vshrq_n_u8(c0, 4)),
								 vqtbl1q_u8(t1, vshrq_n_u8(c1, 4)));

		ACCUM_RES(lo, accu0, accu1);
		ACCUM_RES(hi, accu2, accu3);
	}

	/* Remove upper byte contamination from even-byte accumulators */
	accu0 = vsubq_u16(accu0, vshlq_n_u16(accu1, 8));
	accu2 = vsubq_u16(accu2, vshlq_n_u16(accu3, 8));

	vst1q_u16(accum, accu0);
	vst1q_u16(accum + 8, accu1);
	vst1q_u16(accum + 16, accu2);
	vst1q_u16(accum + 24, accu3);
}

#undef ACCUM_RES

/* Fraction bits the table is built with before rounding to 8 bits. */
#define LUT_FRAC_BITS 7

/*
 * Build the 8-bit table, one subquantizer's 16 entries per step. The four
 * scaled query values go to fixed point, and the entries are their subset
 * sums in 16-bit lanes.
 */
void
vs_fastscan_build_lut_neon(
		const float *transformed,
		Dimension	 dim,
		uint8_t		*lut_out,
		float		*delta_out,
		float		*bias_out)
{
	uint32_t nsq	   = VS_FASTSCAN_NSQ(dim);
	uint32_t nsq_pairs = VS_FASTSCAN_NSQ_PAIRS(dim);

	float delta;

	if (dim % 16 == 0)
	{
		/* As vs_fastscan_lut_scale, four subquantizers at a time. */
		float32x4_t neg	  = vdupq_n_f32(0.0f);
		float32x4_t width = vdupq_n_f32(0.0f);

		for (Dimension d = 0; d < dim; d += 16)
		{
			float32x4x4_t v = vld4q_f32(transformed + d);

			neg = vaddq_f32(
					neg,
					vaddq_f32(vaddq_f32(vminq_f32(v.val[0], vdupq_n_f32(0)),
										vminq_f32(v.val[1], vdupq_n_f32(0))),
							  vaddq_f32(vminq_f32(v.val[2], vdupq_n_f32(0)),
										vminq_f32(v.val[3], vdupq_n_f32(0)))));
			width = vmaxq_f32(
					width,
					vaddq_f32(vaddq_f32(vabsq_f32(v.val[0]),
										vabsq_f32(v.val[1])),
							  vaddq_f32(vabsq_f32(v.val[2]),
										vabsq_f32(v.val[3]))));
		}

		float range = vmaxvq_f32(width);

		if (range < VS_FASTSCAN_MIN_RANGE)
			range = VS_FASTSCAN_MIN_RANGE;
		*bias_out = vaddvq_f32(neg);
		delta	  = range / (float)VS_FASTSCAN_LUT_MAX;
	}
	else
		delta = vs_fastscan_lut_scale(transformed, dim, bias_out);

	float inv_delta = 1.0f / delta;
	*delta_out		= delta;

	memset(lut_out, 0, nsq_pairs * 2 * 16);

	/* Lanes of the low eight entries that include dimension 0, 1 and 2,
	 * as byte indexes into the four 16-bit values; 0xFF reads as zero. */
	static const uint8_t pick0[16] = {
			0xFF, 0xFF, 0, 1, 0xFF, 0xFF, 0, 1,
			0xFF, 0xFF, 0, 1, 0xFF, 0xFF, 0, 1};
	static const uint8_t pick1[16] = {
			0xFF, 0xFF, 0xFF, 0xFF, 2, 3, 2, 3,
			0xFF, 0xFF, 0xFF, 0xFF, 2, 3, 2, 3};
	static const uint8_t pick2[16] = {
			0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
			4,	  5,	4,	  5,	4,	  5,	4,	  5};
	static const uint8_t pick3[16] = {
			6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7};

	const uint8x16_t idx0 = vld1q_u8(pick0);
	const uint8x16_t idx1 = vld1q_u8(pick1);
	const uint8x16_t idx2 = vld1q_u8(pick2);
	const uint8x16_t idx3 = vld1q_u8(pick3);
	const int16x4_t	 zero = vdup_n_s16(0);
	const int16_t	 half = 1 << (LUT_FRAC_BITS - 1);

	for (uint32_t sq = 0; sq < nsq; sq++)
	{
		Dimension	 base	 = sq * 4;
		float		 tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
		const float *q		 = transformed + base;

		if (vs_unlikely(base + 4 > dim))
		{
			memcpy(tail, q, (dim - base) * sizeof(float));
			q = tail;
		}

		int16x4_t s = vmovn_s32(vcvtq_n_s32_f32(
				vmulq_n_f32(vld1q_f32(q), inv_delta), LUT_FRAC_BITS));

		/* Shift the subquantizer's smallest entry to zero; half rounds. */
		int16_t	   f0 = half - vaddv_s16(vmin_s16(s, zero));
		uint8x16_t sb = vreinterpretq_u8_s16(vcombine_s16(s, zero));

		int16x8_t lo = vaddq_s16(
				vaddq_s16(vreinterpretq_s16_u8(vqtbl1q_u8(sb, idx0)),
						  vreinterpretq_s16_u8(vqtbl1q_u8(sb, idx1))),
				vaddq_s16(vreinterpretq_s16_u8(vqtbl1q_u8(sb, idx2)),
						  vdupq_n_s16(f0)));
		int16x8_t hi =
				vaddq_s16(lo, vreinterpretq_s16_u8(vqtbl1q_u8(sb, idx3)));

		vst1q_u8(lut_out + sq * 16,
				 vcombine_u8(vqshrun_n_s16(lo, LUT_FRAC_BITS),
							 vqshrun_n_s16(hi, LUT_FRAC_BITS)));
	}
}

#undef LUT_FRAC_BITS

/* ----------------------------------------------------------------
 * NEON high-accuracy accumulate (uint16 LUT → int32 output)
 *
 * Two VQTBL1 passes per code block: one for lo-byte table, one for
 * hi-byte table. Result = lo + (hi << 8) widened to int32.
 *
 * LUT layout per group of 4 sqs (128B):
 *   bytes 0..63: 4 x 16-byte lo-byte tables
 *   bytes 64..127: 4 x 16-byte hi-byte tables
 * ---------------------------------------------------------------- */

#define HACC_ACCUM(res, a_even, a_odd)                            \
	do                                                            \
	{                                                             \
		uint16x8_t r16_ = vreinterpretq_u16_u8(res);              \
		a_even			= vaddq_u16(a_even, r16_);                \
		a_odd			= vaddq_u16(a_odd, vshrq_n_u16(r16_, 8)); \
	} while (0)

void
vs_fastscan_accumulate_hacc_neon(
		const uint8_t *codes,
		const uint8_t *lut,
		int32_t		  *accum,
		Dimension	   dim)
{
	uint32_t		 nsq	 = VS_FASTSCAN_NSQ(dim);
	const uint8x16_t lo_mask = vdupq_n_u8(0x0F);

	/* Dual accumulator banks (A, B) for unrolled iterations.
	 * For paired sqs (m, m+1) with m even, m%4 is 0 or 2, so both
	 * tables live in adjacent 16-byte slots within the same 128B
	 * group-of-4 LUT block — adjacent loads. */
	uint16x8_t accu_loA[4], accu_loB[4];
	uint16x8_t accu_hiA[4], accu_hiB[4];
	for (int k = 0; k < 4; k++)
	{
		accu_loA[k] = vdupq_n_u16(0);
		accu_loB[k] = vdupq_n_u16(0);
		accu_hiA[k] = vdupq_n_u16(0);
		accu_hiB[k] = vdupq_n_u16(0);
	}

	uint32_t nsq_paired = nsq & ~1u;
	uint32_t m;
	for (m = 0; m < nsq_paired; m += 2)
	{
		uint8x16_t c0 = vld1q_u8(codes);
		uint8x16_t c1 = vld1q_u8(codes + 16);

		uint8x16_t lo0 = vandq_u8(c0, lo_mask);
		uint8x16_t hi0 = vshrq_n_u8(c0, 4);
		uint8x16_t lo1 = vandq_u8(c1, lo_mask);
		uint8x16_t hi1 = vshrq_n_u8(c1, 4);

		uint32_t	   g4  = m / 4;
		uint32_t	   p4  = m & 3; /* 0 or 2 since m is even */
		const uint8_t *loA = lut + g4 * 128 + p4 * 16;
		const uint8_t *hiA = loA + 64;

		uint8x16_t tab_loA = vld1q_u8(loA);
		uint8x16_t tab_loB = vld1q_u8(loA + 16);
		uint8x16_t tab_hiA = vld1q_u8(hiA);
		uint8x16_t tab_hiB = vld1q_u8(hiA + 16);

		HACC_ACCUM(vqtbl1q_u8(tab_loA, lo0), accu_loA[0], accu_loA[1]);
		HACC_ACCUM(vqtbl1q_u8(tab_loA, hi0), accu_loA[2], accu_loA[3]);
		HACC_ACCUM(vqtbl1q_u8(tab_hiA, lo0), accu_hiA[0], accu_hiA[1]);
		HACC_ACCUM(vqtbl1q_u8(tab_hiA, hi0), accu_hiA[2], accu_hiA[3]);

		HACC_ACCUM(vqtbl1q_u8(tab_loB, lo1), accu_loB[0], accu_loB[1]);
		HACC_ACCUM(vqtbl1q_u8(tab_loB, hi1), accu_loB[2], accu_loB[3]);
		HACC_ACCUM(vqtbl1q_u8(tab_hiB, lo1), accu_hiB[0], accu_hiB[1]);
		HACC_ACCUM(vqtbl1q_u8(tab_hiB, hi1), accu_hiB[2], accu_hiB[3]);

		codes += 32;
	}

	uint16x8_t accu_lo[4];
	uint16x8_t accu_hi[4];
	for (int k = 0; k < 4; k++)
	{
		accu_lo[k] = vaddq_u16(accu_loA[k], accu_loB[k]);
		accu_hi[k] = vaddq_u16(accu_hiA[k], accu_hiB[k]);
	}

	/* Odd-tail single sq if nsq is odd */
	if (m < nsq)
	{
		uint8x16_t c  = vld1q_u8(codes);
		uint8x16_t lo = vandq_u8(c, lo_mask);
		uint8x16_t hi = vshrq_n_u8(c, 4);

		uint32_t	   g4 = m / 4;
		uint32_t	   p4 = m & 3;
		const uint8_t *l  = lut + g4 * 128 + p4 * 16;
		const uint8_t *h  = l + 64;

		uint8x16_t tab_lo = vld1q_u8(l);
		uint8x16_t tab_hi = vld1q_u8(h);

		HACC_ACCUM(vqtbl1q_u8(tab_lo, lo), accu_lo[0], accu_lo[1]);
		HACC_ACCUM(vqtbl1q_u8(tab_lo, hi), accu_lo[2], accu_lo[3]);
		HACC_ACCUM(vqtbl1q_u8(tab_hi, lo), accu_hi[0], accu_hi[1]);
		HACC_ACCUM(vqtbl1q_u8(tab_hi, hi), accu_hi[2], accu_hi[3]);
	}

	/* Remove upper byte contamination from even-byte accumulators.
	 * The odd-byte accumulators (1, 3) are already clean. */
	accu_lo[0] = vsubq_u16(accu_lo[0], vshlq_n_u16(accu_lo[1], 8));
	accu_lo[2] = vsubq_u16(accu_lo[2], vshlq_n_u16(accu_lo[3], 8));
	accu_hi[0] = vsubq_u16(accu_hi[0], vshlq_n_u16(accu_hi[1], 8));
	accu_hi[2] = vsubq_u16(accu_hi[2], vshlq_n_u16(accu_hi[3], 8));

	/* Combine lo + (hi << 8) into int32 output.
	 * accu_lo[k] / accu_hi[k] each hold u16 results for 8 vectors:
	 *   k=0 -> vectors 0..7,  k=1 -> vectors 8..15
	 *   k=2 -> vectors 16..23, k=3 -> vectors 24..31 */
	for (int blk = 0; blk < 4; blk++)
	{
		uint32x4_t lo_lo = vmovl_u16(vget_low_u16(accu_lo[blk]));
		uint32x4_t lo_hi = vmovl_u16(vget_high_u16(accu_lo[blk]));
		uint32x4_t hi_lo = vmovl_u16(vget_low_u16(accu_hi[blk]));
		uint32x4_t hi_hi = vmovl_u16(vget_high_u16(accu_hi[blk]));

		int32x4_t r_lo = vreinterpretq_s32_u32(
				vaddq_u32(lo_lo, vshlq_n_u32(hi_lo, 8)));
		int32x4_t r_hi = vreinterpretq_s32_u32(
				vaddq_u32(lo_hi, vshlq_n_u32(hi_hi, 8)));

		vst1q_s32(accum + blk * 8, r_lo);
		vst1q_s32(accum + blk * 8 + 4, r_hi);
	}
}

#undef HACC_ACCUM

#endif /* aarch64 */

#endif /* VS_SIMD_FULL */
