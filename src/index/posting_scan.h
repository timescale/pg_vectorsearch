/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * posting_scan.h - Posting list scan with RaBitQ scoring and pruning
 *
 * Scans posting data (paged or flat), computes batch RaBitQ
 * distances, prunes via error bounds, and inserts survivors into
 * a VsTopK with approximate distances. Reranking with exact
 * distances is the caller's responsibility.
 *
 * Usage (paged mode):
 *   PrismPostingScan scan;
 *   prism_posting_scan_init(&scan, storage, page_base, params, dim,
 *                         prism_posting_max_entries(dim));
 *   prism_posting_scan_begin_cluster(&scan, qstate, posting_head);
 *   prism_posting_scan_cluster(&scan, &topk);
 *   prism_posting_scan_end_cluster(&scan);
 *
 * Usage (flat mode):
 *   prism_posting_scan_begin_flat(&scan, qstate, flat_buf);
 *   prism_posting_scan_cluster(&scan, &topk);
 *   prism_posting_scan_end_cluster(&scan);
 *
 *   prism_posting_scan_cleanup(&scan);
 */

#ifndef PRISM_POSTING_SCAN_H
#define PRISM_POSTING_SCAN_H

#include "algo/topk.h"
#include "index/posting_page.h"
#include "index/storage.h"
#include "quant/rabitq.h"

/* ----------------------------------------------------------------
 * Scan state
 * ---------------------------------------------------------------- */

typedef struct PrismPostingScan
{
	/* Configuration (set at init, constant across clusters) */
	VsStorage		   *storage;   /* NULL for flat mode */
	char			   *page_base; /* direct page pointer (bypass vtable) */
	const RaBitQParams *params;
	Dimension			dim;
	uint32_t			packed_bytes; /* VS_RABITQ_BYTES(dim) */
	uint32_t max_entries_cap;		  /* page_distances/page_scratch capacity;
									   * trusted bound for on-disk entry_count */

	/* Per-cluster state (set at begin_cluster/begin_flat) */
	RaBitQQueryState *qstate;

	/*
	 * Encode reference of the current cluster. Inline float32 layout: NULL,
	 * since prism_posting_scan_pt_centroid reads it from the pinned head
	 * page. Inline float16: pt_ref, widened from the head page.
	 * Spilled layout (prism_posting_spilled): either pt_ref, gathered from
	 * the head's reference chain by begin_cluster, or a buffer the caller
	 * gathered earlier and handed to begin_cluster_at. pt_ref is allocated
	 * once per scan, only when the lists spill or store float16.
	 */
	bool						spilled;
	PrismPostingReferenceFormat ref_format;
	float					   *pt_ref;
	const float				   *cur_ref;

	/* Page iteration — paged mode uses cur_blkno/cur_page,
	 * flat mode sets cur_page to the flat buffer */
	BlockNumber cur_blkno;
	Page		cur_page;  /* current page buffer (from storage or flat) */
	uint32_t	cur_count; /* entries on current page */

	/* Content-based access (header-agnostic) */
	char	*cur_content;	  /* start of SoA data for current page */
	uint32_t cur_max_entries; /* capacity of current page */

	/* Per-page batch results */
	Distance *page_distances; /* [max_entries_per_page] */
	float	 *page_scratch;	  /* [max_entries_per_page] for IP scratch */

	/* The cluster's query sliced into bit planes for the AoS kernel; NULL
	 * where the platform has no sliced kernel. Built on the cluster's first
	 * AoS page. */
	uint8_t *sliced_planes;
	float	 sliced_lo;
	float	 sliced_delta;
	bool	 sliced_valid;

	/* Fastscan scratch buffers (NULL if fastscan not enabled) */
	uint8_t *fs_lut;   /* query LUT */
	int32_t *fs_accum; /* running sums, [MAX_INFLIGHT_GROUPS][32] */
	/* Position in the current list's code stream: bytes consumed, and the
	 * next group to score. Groups in between hold running sums in
	 * fs_accum, indexed by group % PRISM_FASTSCAN_MAX_INFLIGHT_GROUPS. */
	uint64_t fs_stream_pos;
	uint32_t fs_next_group;
	float	 fs_lut_scale; /* LUT dequantization scale */
	float	 fs_lut_bias;  /* LUT dequantization bias */
	int		 fs_lut_bits;  /* 8 or 16 */
	/* Cached at enable_fastscan: the resolved hacc kernel and the AVX-512
	 * capability, which avoid an atomic load + double indirection per
	 * 32-vector group, and the page bounds a fastscan page is checked
	 * against (first vs overflow page). */
	VsFastscanAccumulateHaccFn fs_accum_hacc;
	bool					   fs_has_avx512;
	uint32_t				   fs_cap_first;
	uint32_t				   fs_cap_over;
	uint32_t				   fs_space_first;
	uint32_t				   fs_space_over;

	bool fs_lut_valid; /* LUT built for current cluster */

	/* Stats */
	uint32_t pages_read;	/* posting pages fetched (incl. skipped) */
	uint32_t pages_skipped; /* tombstoned (all-dead) pages skipped, not scored
							 */
	uint32_t entries_scanned;
	uint32_t entries_pruned;
} PrismPostingScan;

/* ----------------------------------------------------------------
 * API
 * ---------------------------------------------------------------- */

/*
 * Initialize scan. Allocates scratch buffers sized for
 * max_entries_per_page.
 *
 * page_base: direct pointer to page array for inline access
 *            (bypasses storage vtable). NULL to use storage vtable.
 */
void prism_posting_scan_init(
		PrismPostingScan		   *scan,
		VsStorage				   *storage,
		char					   *page_base,
		const RaBitQParams		   *params,
		Dimension					dim,
		PrismPostingReferenceFormat ref_format,
		uint32_t					max_entries_per_page);

/*
 * Begin scanning a cluster's posting list (paged mode).
 * qstate must be valid for the duration of the scan.
 */
void prism_posting_scan_begin_cluster(
		PrismPostingScan *scan,
		RaBitQQueryState *qstate,
		BlockNumber		  posting_head);

/*
 * Begin scanning a spilled cluster whose reference the caller already
 * gathered (prism_posting_reference_read): `ref` is the [dim] vector and
 * `entries` the block it reported. Only the head's END page, where the
 * entries start, is read again; the reference pages still count as read for
 * this cluster, as begin_cluster counts them. Only for a spilled dimension;
 * an inline layout has nothing to skip.
 */
void prism_posting_scan_begin_cluster_at(
		PrismPostingScan *scan,
		RaBitQQueryState *qstate,
		BlockNumber		  entries,
		const float		 *ref);

/*
 * Begin scanning a flat posting page.
 */
void prism_posting_scan_begin_flat(
		PrismPostingScan *scan, RaBitQQueryState *qstate, char *flat_buf);

/*
 * End cluster scan. Releases the current page (paged mode).
 */
void prism_posting_scan_end_cluster(PrismPostingScan *scan);

/*
 * Return P^T * centroid for the current cluster. Call after begin_cluster.
 * Returns NULL when an inline cluster has no page loaded; a spilled
 * cluster's reference is known even when it holds no entries.
 */
const float *prism_posting_scan_pt_centroid(const PrismPostingScan *scan);

/* Block after the page the scan is on, InvalidBlockNumber at the chain's end
 * or with no page open. Right after begin_cluster that page is the head. */
BlockNumber prism_posting_scan_next_blkno(const PrismPostingScan *scan);

/*
 * Score and prune a full cluster.
 *
 * Processes every page of the chain, choosing the kernel per page from its
 * format: fastscan pages use the VPSHUFB kernel, which needs
 * prism_posting_scan_enable_fastscan, and AoS pages the 1-bit kernel. A
 * chain may mix both. Paged scans only: a flat buffer has no page header,
 * so standalone scans it with prism_posting_scan_cluster_standalone.
 * Survivors are inserted
 * into topk with approximate (estimated) distances and error bounds
 * via prism_posting_encode_tid(). The caller extracts candidates
 * afterward and reranks with exact distances.
 *
 * The threshold updates progressively as better candidates are
 * found, providing dynamic pruning within the cluster.
 */
void prism_posting_scan_cluster(PrismPostingScan *scan, VsTopK *topk);

/* Score the current page, or a flat buffer, with the AoS kernel. */
void prism_posting_scan_aos_page(PrismPostingScan *scan, VsTopK *topk);

/*
 * Enable fastscan scratch buffers. Call after init if the index
 * may contain fastscan-format pages.
 * lut_bits: 8 for uint8 LUT, 16 for uint16 high-accuracy LUT.
 */
void prism_posting_scan_enable_fastscan(PrismPostingScan *scan, int lut_bits);

/*
 * Free scratch buffers.
 */
void prism_posting_scan_cleanup(PrismPostingScan *scan);

#endif /* PRISM_POSTING_SCAN_H */
