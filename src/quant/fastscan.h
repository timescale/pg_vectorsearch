/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * fastscan.h - VPSHUFB-based fast scan for RaBitQ
 *
 * Repacks 1-bit RaBitQ sign codes into 4-bit nibble layout for
 * VPSHUFB table-lookup distance computation. Processes 32 vectors
 * per batch using the even/odd byte accumulation trick.
 *
 * Based on the approach from the RaBitQ Library (Gao & Long) and
 * FAISS FastScan (Andre et al., "Cache locality is not enough").
 *
 * Data layout per batch of 32 vectors:
 *   - Packed codes: dim/8 columns x 32 bytes, with kPerm0
 *     vector interleaving for even/odd byte accumulation
 *   - LUT: dim/4 subquantizers x 16 uint8 entries
 *
 * Query LUT:
 *   - 16-entry uint8 table per subquantizer, precomputing
 *     partial inner products for all 16 sign combinations
 *   - Quantized from float with linear scale + bias
 *   - De-quantized after accumulation: ip = accum * delta + bias
 */

#ifndef VS_FASTSCAN_H
#define VS_FASTSCAN_H

#include <stdint.h>

#include "core/types.h"

/* Minimum LUT range to avoid division by near-zero */
#define VS_FASTSCAN_MIN_RANGE 1e-10f

/*
 * Largest entry of the 8-bit table. Six bits are as accurate as the scan can
 * use (the 1-bit codes' own error is far larger), and they let a kernel add
 * four looked-up entries in a byte before widening.
 */
#define VS_FASTSCAN_LUT_MAX 63

/* Dimensions per subquantizer */
#define VS_FASTSCAN_SQ_DIM 4

/* Vectors per VPSHUFB batch */
#define VS_FASTSCAN_GROUP 32

/* Number of subquantizers for a given dimension */
#define VS_FASTSCAN_NSQ(dim) \
	(((dim) + VS_FASTSCAN_SQ_DIM - 1) / VS_FASTSCAN_SQ_DIM)

/* Number of subquantizer pairs (two nibbles per byte) */
#define VS_FASTSCAN_NSQ_PAIRS(dim) ((VS_FASTSCAN_NSQ(dim) + 1) / 2)

/* Bytes per 32-vector group in packed fastscan layout.
 * Each column (8 dims = 2 sq) uses 32 bytes. */
#define VS_FASTSCAN_GROUP_BYTES(dim) \
	((uint32_t)(((dim) + 7) / 8) * VS_FASTSCAN_GROUP)

/* Bytes for the query lookup table.
 * nsq_pairs * 2 to include phantom sq when nsq is odd. */
#define VS_FASTSCAN_LUT_BYTES(dim) \
	((uint32_t)VS_FASTSCAN_NSQ_PAIRS(dim) * 2 * 16)

/* Step of the 8-bit table for this query; *bias_out gets its bias. */
float
vs_fastscan_lut_scale(const float *transformed, Dimension dim, float *bias_out);

/*
 * Build a uint8 lookup table per subquantizer from the
 * transformed query vector.
 *
 * lut_out:    output buffer, VS_FASTSCAN_LUT_BYTES(dim) bytes
 * delta_out:  quantization step size for de-quantization
 * bias_out:   LUT min value (sum_vl = vl * nsq)
 */
void vs_fastscan_build_lut(
		const float *transformed,
		Dimension	 dim,
		uint8_t		*lut_out,
		float		*delta_out,
		float		*bias_out);

/*
 * Repack 1-bit RaBitQ codes into fastscan layout with kPerm0
 * vector interleaving for even/odd byte accumulation.
 *
 * Input:  bits_1bit[count * packed_bytes]
 * Output: codes_out[ngroups * group_bytes]
 *
 * Returns the number of 32-vector groups.
 */
uint32_t vs_fastscan_pack_codes(
		const uint8_t *bits_1bit,
		uint32_t	   count,
		Dimension	   dim,
		uint8_t		  *codes_out);

/*
 * Inverse of vs_fastscan_pack_codes: reconstruct per-vector 1-bit codes
 * from the packed fastscan layout. bits_out[count * packed_bytes].
 */
void vs_fastscan_unpack_codes(
		const uint8_t *codes,
		uint32_t	   count,
		Dimension	   dim,
		uint8_t		  *bits_out);

/*
 * Required output buffer size for packed fastscan codes.
 */
static inline uint32_t
vs_fastscan_codes_size(uint32_t count, Dimension dim)
{
	uint32_t ngroups	 = (count + VS_FASTSCAN_GROUP - 1) / VS_FASTSCAN_GROUP;
	uint32_t group_bytes = VS_FASTSCAN_GROUP_BYTES(dim);
	return ngroups * group_bytes;
}

/*
 * VPSHUFB accumulate kernel -- process one 32-vector group.
 *
 * Uses even/odd byte accumulation: 4 uint16 accumulators
 * track vectors {0-7, 8-15, 16-23, 24-31} via kPerm0
 * interleaving. No explicit uint8->uint16 widening in the
 * inner loop.
 *
 * codes:  packed codes for one group
 * lut:    uint8 lookup table
 * accum:  output, 32 uint16 accumulated distances
 * dim:    vector dimension (determines loop count)
 */
void vs_fastscan_accumulate(
		const uint8_t *codes,
		const uint8_t *lut,
		uint16_t	  *accum,
		Dimension	   dim);

/* ----------------------------------------------------------------
 * High-accuracy mode (uint16 LUT → int32 accumulators)
 *
 * Splits each uint16 LUT entry into lo/hi byte tables and does
 * two VPSHUFB passes per code block. ~2× kernel cost but
 * eliminates uint8 quantization error → matches float recall.
 *
 * LUT layout: [lo_64B, hi_64B] interleaved per 4 subquantizers.
 * Total LUT size: 2 × nsq × 16 bytes.
 * ---------------------------------------------------------------- */

/*
 * LUT bytes for high-accuracy (16-bit) mode.
 *
 * Entries are split into lo/hi bytes laid out in 128-byte blocks, one block
 * per group of 4 subquantizers: [4×16 lo][4×16 hi]. The build and accumulate
 * kernels address it as lut + (sq/4)*128 + (sq%4)*16 with the hi half at +64,
 * so the buffer must cover ceil(nsq/4) whole 128-byte blocks. Sizing it from
 * NSQ_PAIRS (ceil(nsq/2)*64) under-allocates by a block whenever nsq mod 4 is
 * 1 or 2 (e.g. dim ≤ 4 → nsq = 1), letting the hi-half store run 64 bytes past
 * the end and corrupt the following allocation.
 */
#define VS_FASTSCAN_LUT_HACC_BYTES(dim) \
	((uint32_t)(((VS_FASTSCAN_NSQ(dim) + 3) / 4) * 128))

/*
 * Build a uint16-precision LUT, split into lo/hi byte tables.
 * Same interface as build_lut but lut_out must be
 * VS_FASTSCAN_LUT_HACC_BYTES(dim) bytes.
 */
void vs_fastscan_build_lut_hacc(
		const float *transformed,
		Dimension	 dim,
		uint8_t		*lut_out,
		float		*delta_out,
		float		*bias_out);

/*
 * High-accuracy accumulate: two VPSHUFB passes per code block.
 * Output is 32 int32 values (not uint16).
 */
/*
 * Function-pointer type of the 16-bit (hacc) accumulate kernel, and a
 * resolver that returns the SIMD variant selected for this CPU
 * (initializing dispatch if needed). Hot per-group callers cache the
 * pointer per scan instead of paying the guarded wrapper's atomic load
 * and double indirection on every group.
 */
typedef void (*VsFastscanAccumulateHaccFn)(
		const uint8_t *codes,
		const uint8_t *lut,
		int32_t		  *accum,
		Dimension	   dim);

VsFastscanAccumulateHaccFn vs_fastscan_get_accumulate_hacc(void);

void vs_fastscan_accumulate_hacc(
		const uint8_t *codes,
		const uint8_t *lut,
		int32_t		  *accum,
		Dimension	   dim);

/* ----------------------------------------------------------------
 * Column ranges
 *
 * Score part of a group: ncols columns (32 bytes each, 8 dimensions of 32
 * vectors) starting at column col, added into accum. Calls over adjacent
 * ranges sum to the whole-group result, so a group can be scored a piece
 * at a time. The SIMD kernels add in 16-bit lanes, so each range is fed to
 * them in pieces of at most VS_FASTSCAN_MAX_KERNEL_COLS columns, which keeps
 * every dimension free of overflow.
 *
 * codes points at column col of the group. The 16-bit-table variant needs
 * an even col, since its table is laid out in 128-byte blocks of two
 * columns.
 * ---------------------------------------------------------------- */

/* Columns a SIMD kernel can add in 16-bit lanes without overflow. */
#define VS_FASTSCAN_MAX_KERNEL_COLS 128u

void vs_fastscan_accumulate_range(
		const uint8_t *codes,
		const uint8_t *lut,
		uint32_t	   col,
		uint32_t	   ncols,
		int32_t		  *accum);

void vs_fastscan_accumulate_hacc_range(
		VsFastscanAccumulateHaccFn fn,
		const uint8_t			  *codes,
		const uint8_t			  *lut,
		uint32_t				   col,
		uint32_t				   ncols,
		int32_t					  *accum);

/*
 * Batch distance computation using fastscan.
 */
struct RaBitQQueryState;

void vs_fastscan_distance_batch(
		const struct RaBitQQueryState *qstate,
		const float					  *f_add,
		const float					  *f_rescale,
		const uint8_t				  *codes,
		uint32_t					   ngroups,
		uint32_t					   count,
		Dimension					   dim,
		float						  *distances,
		uint8_t						  *lut_buf,
		uint16_t					  *accum_buf);

void		vs_fastscan_init_simd(void);
void		vs_fastscan_reset_simd(void);
const char *vs_fastscan_impl_name(void);

/* SIMD implementations */
#ifdef VS_SIMD_FULL
#if defined(__x86_64__) || defined(_M_X64)

void vs_fastscan_accumulate_avx2(
		const uint8_t *codes,
		const uint8_t *lut,
		uint16_t	  *accum,
		Dimension	   dim);

void vs_fastscan_accumulate_hacc_avx2(
		const uint8_t *codes,
		const uint8_t *lut,
		int32_t		  *accum,
		Dimension	   dim);

void vs_fastscan_accumulate_avx512(
		const uint8_t *codes,
		const uint8_t *lut,
		uint16_t	  *accum,
		Dimension	   dim);

void vs_fastscan_build_lut_avx512(
		const float *transformed,
		Dimension	 dim,
		uint8_t		*lut_out,
		float		*delta_out,
		float		*bias_out);

void vs_fastscan_accumulate_hacc_avx512(
		const uint8_t *codes,
		const uint8_t *lut,
		int32_t		  *accum,
		Dimension	   dim);

void vs_fastscan_build_lut_hacc_avx512(
		const float *transformed,
		Dimension	 dim,
		uint8_t		*lut_out,
		float		*delta_out,
		float		*bias_out);

#elif defined(__aarch64__) || defined(_M_ARM64)

void vs_fastscan_accumulate_neon(
		const uint8_t *codes,
		const uint8_t *lut,
		uint16_t	  *accum,
		Dimension	   dim);

void vs_fastscan_build_lut_neon(
		const float *transformed,
		Dimension	 dim,
		uint8_t		*lut_out,
		float		*delta_out,
		float		*bias_out);
void vs_fastscan_accumulate_hacc_neon(
		const uint8_t *codes,
		const uint8_t *lut,
		int32_t		  *accum,
		Dimension	   dim);

#endif
#endif

#endif /* VS_FASTSCAN_H */
