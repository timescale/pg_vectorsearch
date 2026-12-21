/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * query_scan.c - Shared query execution for ANN search
 *
 * Beam search over centroids, posting list scan with RaBitQ
 * scoring, and candidate extraction. All buffers are pre-allocated
 * in init; the per-query path does zero allocations (except rare
 * topk candidate buffer growth).
 */

#include "vs_config.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "algo/topk.h"
#include "algo/vecops.h"
#include "core/injection.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/platform.h"
#include "index/centroid_search.h"
#include "index/posting_page.h"
#include "index/posting_scan.h"
#include "index/query_scan.h"
#include "quant/rabitq.h"

/* ----------------------------------------------------------------
 * Init / cleanup
 * ---------------------------------------------------------------- */

/* Byte budget for the references a spilled probe re-rank keeps for the scan
 * pass (probe_refs). Without it the buffer is nprobe * dim floats, which a
 * query can push past 100 MB by raising nprobe. */
#define PRISM_PROBE_REFS_MAX_BYTES ((size_t)16 * 1024 * 1024)

void
prism_query_state_init(
		PrismQueryState *qs,
		PrismIndexBase	*index,
		uint32_t		 max_k,
		uint32_t		 max_nprobe)
{
	memset(qs, 0, sizeof(*qs));
	qs->index	   = index;
	qs->max_k	   = max_k;
	qs->max_nprobe = max_nprobe;

	prism_index_ensure_rabitq(index);

	/*
	 * Everything below is allocated here, including the contexts the top-k
	 * and the centroid scratch create for themselves, so that the whole
	 * state can be released at once. Parented to the caller's current
	 * context, so a caller that never calls cleanup still loses it with
	 * whatever scope it allocated the state in.
	 */
	qs->memctx			= vs_memctx_create(NULL, "vs query state");
	VsMemCtx caller_ctx = vs_memctx_switch(qs->memctx);

	Dimension dim		   = index->dim;
	uint32_t  packed_bytes = VS_RABITQ_BYTES(dim);

	/* Query buffers */
	qs->query_buf			= vs_alloc(dim * sizeof(float));
	qs->pt_query			= vs_alloc_aligned(dim * sizeof(float), 64);
	qs->beam_transformed	= vs_alloc_aligned(dim * sizeof(float), 64);
	qs->cluster_transformed = vs_alloc_aligned(dim * sizeof(float), 64);
	qs->beam_query_bits		= vs_alloc_aligned(packed_bytes, 64);
	qs->cluster_query_bits	= vs_alloc_aligned(packed_bytes, 64);

	/* Wire up query state buffers */
	qs->beam_qs.transformed	   = qs->beam_transformed;
	qs->beam_qs.query_bits	   = qs->beam_query_bits;
	qs->cluster_qs.transformed = qs->cluster_transformed;
	qs->cluster_qs.query_bits  = qs->cluster_query_bits;

	vs_rabitq_init_query_constants(&qs->beam_qs, dim);
	vs_rabitq_init_query_constants(&qs->cluster_qs, dim);

	/* Beam search results + per-scan scratch.
	 * Pre-allocating the scratch here means prism_centroid_beam_search
	 * skips 8 vs_alloc calls and 2 memory-context creations on
	 * every query (the largest remaining source of per-query
	 * allocator traffic after the dedup-gens fix). Sized to the
	 * worst case beam_width == max_nprobe. */
	qs->beam_results	 = vs_alloc(max_nprobe * sizeof(PrismCentroidResult));
	qs->centroid_scratch = prism_centroid_scratch_create(dim, max_nprobe);

	/* Probe-order scratch (exact centroid re-rank of the expanded
	 * probe set; see prism_query_set_probe_expand). */
	qs->probe_dists = vs_alloc(max_nprobe * sizeof(float));
	qs->probe_order = vs_alloc(max_nprobe * sizeof(uint32_t));
	qs->probe_next	= vs_alloc(max_nprobe * sizeof(BlockNumber));
	/* probe_refs / probe_entries (spilled layout only) are sized on the
	 * first expanded probe set, to the clusters it routed: dim floats per
	 * cluster is the largest buffer a scan state owns, and a query whose
	 * probe set is never expanded has no use for it. */
	qs->probe_refs_max = (uint32_t)(PRISM_PROBE_REFS_MAX_BYTES /
									((size_t)dim * sizeof(float)));

	/* Top-K */
	vs_topk_init(&qs->topk, max_k);

	/* Scored rows waiting to be reranked */
	qs->store = prism_candidate_store_create(qs->memctx, index->has_replicas);
	qs->rerank_ctx = vs_memctx_create(qs->memctx, "prism rerank");

	/* Posting scan iterator */
	uint32_t max_entries = prism_posting_max_entries(dim);
	prism_posting_scan_init(
			&qs->pscan,
			index->posting_storage,
			index->page_base,
			index->params,
			dim,
			index->ref_format,
			max_entries);

	vs_memctx_switch(caller_ctx);
}

void
prism_query_state_cleanup(PrismQueryState *qs)
{
	if (qs == NULL)
		return;

	/*
	 * The pinned page first: it is the one resource the state holds that is
	 * not memory, and deleting the context below would strand it.
	 */
	prism_posting_scan_cleanup(&qs->pscan);

	/* Sub-contexts before the context that parents them. */
	vs_topk_cleanup(&qs->topk);
	prism_centroid_scratch_free(qs->centroid_scratch);
	qs->centroid_scratch = NULL;

	if (qs->memctx != NULL)
	{
		vs_memctx_delete(qs->memctx);
		qs->memctx = NULL;
	}
}

/* ----------------------------------------------------------------
 * Per-query execution
 * ---------------------------------------------------------------- */

/* The vector a query is searched with, once prepare_query has run. */
static const float *
prepared_query(const PrismQueryState *qs, const float *query)
{
	if (qs->index->metric == DISTANCE_COSINE || qs->query_undefined)
		return qs->query_buf;

	return query;
}

/*
 * Normalize a cosine query into the query buffer. A NULL query, or one
 * without direction under cosine, has no distance to any row, so any rows
 * answer it. Search with a unit vector to find some.
 */
static const float *
prepare_query(PrismQueryState *qs, const float *query)
{
	Dimension dim	 = qs->index->dim;
	bool	  cosine = qs->index->metric == DISTANCE_COSINE;

	qs->query_undefined = query == NULL ||
						  (cosine &&
						   !vs_l2_normalize_to(query, qs->query_buf, dim));

	if (qs->query_undefined)
	{
		memset(qs->query_buf, 0, dim * sizeof(float));
		qs->query_buf[0] = 1.0f;
	}

	return prepared_query(qs, query);
}

static uint32_t
search_centroids(
		PrismQueryState			 *qs,
		const float				 *qvec,
		uint32_t				  nprobe,
		VsDistanceMode			  mode,
		PrismCentroidSearchStats *beam_stats)
{
	const PrismIndexBase *idx = qs->index;
	Dimension			  dim = idx->dim;

	RaBitQQueryState *rqs = NULL;
	if (idx->centroid_format == PRISM_CENTROID_FMT_RABITQ ||
		idx->centroid_format == PRISM_CENTROID_FMT_FASTSCAN)
	{
		vs_rabitq_init_query_state(
				&qs->beam_qs, qs->pt_query, idx->pt_global_mean, dim, mode);
		rqs = &qs->beam_qs;
	}

	uint32_t beam_w = prism_query_beam_width(
			nprobe, idx->nlist, idx->fan_out, idx->centroid_beam_scale);

	PrismCentroidSearchState search = {
			.qstate		 = rqs,
			.query		 = qvec,
			.storage	 = idx->centroid_storage,
			.beam_width	 = beam_w,
			.nprobe		 = nprobe,
			.dim		 = dim,
			.metric		 = idx->metric,
			.error_scale = idx->centroid_error_scale,
			.scratch	 = qs->centroid_scratch,
			/* NULL on every query path; only the build route sets it. */
			.exact_internal = idx->exact_internal,
	};

	return prism_centroid_beam_search(
			&search,
			idx->first_centroid,
			idx->nlevels,
			qs->beam_results,
			NULL,
			beam_stats);
}

/* Probe-order refinement factor (prism.probe_expand); see query_scan.h.
 * Enabled by default: expansion gains saturate around a factor of 2,
 * so 2.0 captures ~all the recall benefit of exact probe ordering.
 * 1.0 means no expansion (identity). */
static double g_probe_expand = 2.0;

/* Cap on extra routed candidates. At large nprobe a deep scan already
 * covers cluster membership, so ordering refinement adds little while
 * the phase-A cost keeps growing linearly; capping the expansion keeps
 * the overhead bounded (measured to retain nearly all of the recall
 * gain at high nprobe). */
#define PRISM_PROBE_EXPAND_MAX_EXTRA 256

void
prism_query_set_probe_expand(double expand)
{
	g_probe_expand = expand;
}

/*
 * Centroid slots the beam keeps at each intermediate level.
 *
 * Starts at a fraction of nprobe and is then raised by three floors, each
 * of which exists because dropping below it loses leaves outright rather
 * than merely ranking them lower:
 *
 *   - Routing floor. Below PRISM_CENTROID_BEAM_FLOOR a scaled-down beam saves
 *     almost nothing and mis-routes, so the beam covers every probed list.
 *
 *   - Coverage floor. A kept set of beam_w parents exposes at most
 *     beam_w * fan_out leaves, so returning nprobe of them needs
 *     ceil(nprobe / fan_out) parents.
 *
 *   - Probe-everything floor. The coverage floor assumes every child
 *     carries fan_out leaves; an unbalanced tree holds fewer, so once
 *     nprobe covers every leaf the beam keeps whole levels.
 *
 * Called by prism_query_execute and by the cost model, which prices a page
 * read per kept slot per level.
 */
uint32_t
prism_query_beam_width(
		uint32_t nprobe, uint32_t nlist, uint32_t fan_out, double beam_scale)
{
	uint32_t beam_w = (uint32_t)((double)nprobe * beam_scale);

	if (beam_w < 1)
		beam_w = 1;

	uint32_t floor_w = nprobe < PRISM_CENTROID_BEAM_FLOOR
							 ? nprobe
							 : PRISM_CENTROID_BEAM_FLOOR;

	if (beam_w < floor_w)
		beam_w = floor_w;

	if (fan_out > 0)
	{
		floor_w = (nprobe + fan_out - 1) / fan_out;
		if (beam_w < floor_w)
			beam_w = floor_w;
	}

	if (nlist > 0 && nprobe >= nlist && beam_w < nprobe)
		beam_w = nprobe;

	return beam_w;
}

/*
 * Leaf clusters the centroid beam routes to when the scan will read nprobe
 * of them, capped at cap (the most the caller can route to: the scan's beam
 * capacity, or the number of posting lists).
 *
 * Exact centroid formats need no expansion -- their probe order is already
 * correct -- so those route exactly nprobe. Compressed formats route more
 * and let phase A re-rank the wider set on exact distances, keeping the
 * best nprobe of them.
 *
 * Called by prism_query_execute and by the cost model, which prices one head
 * page read per routed cluster.
 */
uint32_t
prism_query_routed_clusters(
		uint32_t nprobe, uint32_t cap, PrismCentroidFormat centroid_format)
{
	if (g_probe_expand <= 1.0 || centroid_format == PRISM_CENTROID_FMT_FLOAT ||
		centroid_format == PRISM_CENTROID_FMT_HALF)
		return nprobe;

	double	 expanded = (double)nprobe * g_probe_expand;
	uint32_t n_route  = (uint32_t)(expanded + 0.5);

	if (n_route > nprobe + PRISM_PROBE_EXPAND_MAX_EXTRA)
		n_route = nprobe + PRISM_PROBE_EXPAND_MAX_EXTRA;
	if (n_route > cap)
		n_route = cap;
	if (n_route < nprobe)
		n_route = nprobe;

	return n_route;
}

/* Adaptive probing (prism.adaptive_probing); see query_scan.h. */
static bool	  g_adaptive_probing		  = false;
static double g_adaptive_probing_patience = 8.0;

/*
 * Fewest lists an adaptive scan lets pass without improving the top-k
 * before it stops: this many, or one in PRISM_ADAPTIVE_MIN_DIVISOR of
 * nprobe where that is more. Useful lists often follow a run of useless
 * ones, and the run grows with the depth a query is allowed to reach.
 */
#define PRISM_ADAPTIVE_MIN_LISTS   16
#define PRISM_ADAPTIVE_MIN_DIVISOR 16

void
prism_query_set_adaptive_probing(bool enabled)
{
	g_adaptive_probing = enabled;
}

void
prism_query_set_adaptive_probing_patience(double patience)
{
	g_adaptive_probing_patience = patience;
}

/*
 * Lists an adaptive scan of up to nprobe lets pass without improving the
 * top-k, when the last list to improve it was at rank last_improve.
 */
static uint32_t
adaptive_probing_patience(uint32_t nprobe, uint32_t last_improve)
{
	uint32_t min_lists = nprobe / PRISM_ADAPTIVE_MIN_DIVISOR;

	if (min_lists < PRISM_ADAPTIVE_MIN_LISTS)
		min_lists = PRISM_ADAPTIVE_MIN_LISTS;

	double patience = g_adaptive_probing_patience * (double)last_improve;

	if (patience <= (double)min_lists)
		return min_lists;
	if (patience >= (double)nprobe)
		return nprobe;
	return (uint32_t)patience;
}

/* Lists the scan reads ahead of the one it is scoring, the pages it assumes
 * a list's run holds before it has measured any, and the most it asks for. */
#define PRISM_READAHEAD_LISTS		  64
#define PRISM_READAHEAD_RUN_PAGES	  8
#define PRISM_READAHEAD_MAX_RUN_PAGES 64

/* qsort comparator for probe_order indices by probe_dists (context via
 * a file-static base pointer; the scan path is single-threaded per
 * backend). */
static const float *g_probe_sort_dists;

static int
cmp_probe_order(const void *a, const void *b)
{
	float da = g_probe_sort_dists[*(const uint32_t *)a];
	float db = g_probe_sort_dists[*(const uint32_t *)b];
	if (da < db)
		return -1;
	if (da > db)
		return 1;
	return 0;
}

static void
scan_clusters(
		PrismQueryState			  *qs,
		const PrismCentroidResult *beam_results,
		uint32_t				   n_results,
		uint32_t				   scan_limit,
		VsDistanceMode			   mode,
		VsTopK					  *topk,
		PrismQueryStats			  *stats)
{
	const PrismIndexBase *idx = qs->index;
	Dimension			  dim = idx->dim;

	qs->pscan.storage = idx->posting_storage;

	/*
	 * Warm the cache before the serial per-cluster reads below. Both the
	 * Phase-A re-rank and the scan itself fetch each probed cluster's head
	 * page one at a time; on a cold buffer cache that is a string of
	 * synchronous random reads. Issue async prefetches for every head up
	 * front so the reads overlap. Best-effort and a no-op where the storage
	 * has no prefetch (standalone) or the page is already resident.
	 */
	uint32_t ref_pages = prism_posting_reference_pages(dim, idx->ref_format);
	for (uint32_t j = 0; j < n_results; j++)
	{
		BlockNumber head = beam_results[j].posting_head;

		if (head == InvalidBlockNumber)
			continue;
		vs_storage_prefetch(qs->pscan.storage, head);
		/* A spilled list's reference pages follow its head in the bulk-built
		 * region; a split-created list has them wherever the split appended,
		 * so for it this warms a page the gather may not read. */
		for (uint32_t r = 1; r < ref_pages; r++)
			vs_storage_prefetch(qs->pscan.storage, head + r);
	}

	/*
	 * Phase A (when the probe set was expanded, or the scan is adaptive and
	 * the centroids compressed): re-rank the routed
	 * clusters by EXACT query-centroid distance. The beam's RaBitQ
	 * distances are 1-bit estimates whose noise scrambles the probe
	 * order; each cluster's first posting page stores the full-precision
	 * rotated centroid, so one page read + one O(dim) distance per
	 * candidate recovers the true order. Only the best `scan_limit`
	 * clusters are then scanned.
	 */
	const uint32_t *order  = NULL;
	uint32_t		n_scan = n_results;

	/* An adaptive scan stops on the order alone, so it needs the exact one
	 * even where no extra clusters were routed to choose among. */
	bool exact_centroids = idx->centroid_format == PRISM_CENTROID_FMT_FLOAT ||
						   idx->centroid_format == PRISM_CENTROID_FMT_HALF;

	if (n_results > scan_limit || (g_adaptive_probing && !exact_centroids))
	{
		/* Clusters past probe_refs_max keep no reference and gather it
		 * again when scanned. */
		uint32_t want = n_results < qs->probe_refs_max ? n_results
													   : qs->probe_refs_max;

		if (qs->pscan.spilled && qs->probe_refs_cap < want)
		{
			/*
			 * Grow geometrically, up to max_nprobe and the byte budget. The
			 * standalone arena frees nothing until its context goes, and
			 * this one outlives the query -- growing to exactly the size
			 * asked for would keep every smaller buffer from earlier
			 * queries alive.
			 */
			uint32_t cap = qs->probe_refs_cap * 2;
			if (cap > qs->max_nprobe)
				cap = qs->max_nprobe;
			if (cap > qs->probe_refs_max)
				cap = qs->probe_refs_max;
			if (cap < want)
				cap = want;
			VsMemCtx caller_ctx = vs_memctx_switch(qs->memctx);

			if (qs->probe_refs != NULL)
			{
				vs_free(qs->probe_refs);
				vs_free(qs->probe_entries);
			}
			qs->probe_refs	   = vs_alloc((size_t)cap * dim * sizeof(float));
			qs->probe_entries  = vs_alloc(cap * sizeof(BlockNumber));
			qs->probe_refs_cap = cap;
			vs_memctx_switch(caller_ctx);
		}

		for (uint32_t j = 0; j < n_results; j++)
		{
			qs->probe_order[j] = j;
			qs->probe_dists[j] = FLT_MAX;
			qs->probe_next[j]  = InvalidBlockNumber;

			BlockNumber ph = beam_results[j].posting_head;
			if (ph == InvalidBlockNumber)
				continue;

			if (qs->pscan.spilled)
			{
				/* Spilled: gather once and keep it for the scan pass where
				 * the buffer has a slot, else gather into the scan's own
				 * scratch and keep only the distance. */
				bool		saved	= j < qs->probe_refs_cap;
				float	   *ref		= saved ? qs->probe_refs + (size_t)j * dim
											: qs->pscan.pt_ref;
				BlockNumber entries = prism_posting_reference_read(
						qs->pscan.storage, ph, dim, qs->pscan.ref_format, ref);

				if (saved)
					qs->probe_entries[j] = entries;
				qs->probe_dists[j] =
						vs_l2_distance_squared(qs->pt_query, ref, dim);
				continue;
			}

			prism_posting_scan_begin_cluster(&qs->pscan, &qs->cluster_qs, ph);
			const float *pt_cent = prism_posting_scan_pt_centroid(&qs->pscan);
			if (pt_cent != NULL)
				qs->probe_dists[j] =
						vs_l2_distance_squared(qs->pt_query, pt_cent, dim);
			qs->probe_next[j] = prism_posting_scan_next_blkno(&qs->pscan);
			prism_posting_scan_end_cluster(&qs->pscan);
		}

		g_probe_sort_dists = qs->probe_dists;
		qsort(qs->probe_order, n_results, sizeof(uint32_t), cmp_probe_order);

		order = qs->probe_order;
		if (n_scan > scan_limit)
			n_scan = scan_limit;
	}

	uint32_t total_pages   = 0;
	uint32_t total_skipped = 0;
	uint32_t total_entries = 0;
	uint32_t scanned	   = 0;
	uint32_t last_improve  = 0;
	bool	 stopped_early = false;

	/*
	 * Read-ahead. The bulk build writes a list's continuation pages as one
	 * run, apart from its head, and the re-rank above noted where each run
	 * starts. Advising the storage of the runs of the next few lists lets
	 * their reads overlap with scoring instead of each page stalling the
	 * scan in turn. A run's length is not known ahead of reading it, so it
	 * is taken from the lists scanned so far.
	 */
	uint32_t ahead	   = 0; /* next position in order[] to read ahead */
	uint32_t run_pages = PRISM_READAHEAD_RUN_PAGES;
	uint32_t run_total = 0;

	for (uint32_t r = 0; r < n_scan; r++)
	{
		uint32_t	j  = order ? order[r] : r;
		BlockNumber ph = beam_results[j].posting_head;

		if (order != NULL)
		{
			uint32_t until = r + PRISM_READAHEAD_LISTS;

			if (until > n_scan)
				until = n_scan;
			if (g_adaptive_probing)
			{
				/* Only as far as the scan is sure to go: a list read
				 * ahead and then not scanned is wasted I/O. */
				uint32_t sure =
						last_improve +
						adaptive_probing_patience(scan_limit, last_improve) +
						2;

				if (until > sure)
					until = sure;
			}
			if (ahead < r)
				ahead = r;
			for (; ahead < until; ahead++)
				vs_storage_prefetch_range(
						qs->pscan.storage,
						qs->probe_next[order[ahead]],
						run_pages);
		}
		if (ph == InvalidBlockNumber)
			continue;

		/* Diagnostic: stamp candidates inserted while scanning this cluster
		 * with its scan rank r (the position in the exact-re-ranked probe
		 * order, not the beam index j), so the deepest contributing rank
		 * measures how many probed clusters the query actually needed. */
		topk->cur_src = r;

		if (order != NULL && j < qs->probe_refs_cap)
			prism_posting_scan_begin_cluster_at(
					&qs->pscan,
					&qs->cluster_qs,
					qs->probe_entries[j],
					qs->probe_refs + (size_t)j * dim);
		else
			prism_posting_scan_begin_cluster(&qs->pscan, &qs->cluster_qs, ph);

		const float *pt_cent = prism_posting_scan_pt_centroid(&qs->pscan);
		if (pt_cent == NULL)
		{
			prism_posting_scan_end_cluster(&qs->pscan);
			continue;
		}

		vs_rabitq_init_query_state(
				&qs->cluster_qs, qs->pt_query, pt_cent, dim, mode);

		Distance threshold_before = vs_topk_threshold(topk);
		uint32_t admitted_before  = topk->ub_admitted;

		prism_posting_scan_cluster(&qs->pscan, topk);
		total_pages += qs->pscan.pages_read;
		total_skipped += qs->pscan.pages_skipped;
		total_entries += qs->pscan.entries_scanned;
		prism_posting_scan_end_cluster(&qs->pscan);
		scanned++;

		/* Size the next runs a quarter over the mean seen so far. */
		run_total += qs->pscan.pages_read > 0 ? qs->pscan.pages_read - 1 : 0;
		run_pages = (run_total + run_total / 4) / scanned + 1;
		if (run_pages > PRISM_READAHEAD_MAX_RUN_PAGES)
			run_pages = PRISM_READAHEAD_MAX_RUN_PAGES;

		if (!g_adaptive_probing)
			continue;

		/*
		 * A list improves the top-k by filling it, by lowering the k-th
		 * bound, or by replacing an entry level with others at that bound,
		 * which leaves the bound where it was.
		 */
		if (topk->ub_count < topk->k ||
			vs_topk_threshold(topk) < threshold_before ||
			topk->ub_admitted != admitted_before)
			last_improve = r;
		else if (
				r - last_improve >
				adaptive_probing_patience(scan_limit, last_improve))
		{
			stopped_early = r + 1 < n_scan;
			break;
		}
	}

	qs->pscan.storage = NULL;

	if (stats != NULL)
	{
		stats->clusters_scanned		   = scanned;
		stats->adaptive_probing		   = g_adaptive_probing;
		stats->stopped_early		   = stopped_early;
		stats->posting_pages_read	   = total_pages;
		stats->posting_pages_skipped   = total_skipped;
		stats->posting_entries_scanned = total_entries;
	}
}

/* Monotonic nanosecond clock for per-phase query instrumentation. */
static inline uint64_t
prism_query_now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * VS_NS_PER_SEC + (uint64_t)ts.tv_nsec;
}

/* Fewest and most rows a rerank past the first takes from the store */
#define PRISM_REFILL_MIN_ROWS 64
#define PRISM_REFILL_MAX_ROWS 4096

/*
 * Rerank up to max_rows more rows from the store, the nearest by
 * approximate distance, and add them to the reranked rows. Without rerank
 * the rows are added at their approximate distance. Returns false when
 * the store had no rows left.
 */
static bool
rerank_from_store(PrismQueryState *qs, uint32_t max_rows)
{
	uint32_t		   ncands;
	const VsTopKEntry *cands = prism_candidate_store_take_unique(
			qs->store, max_rows, !qs->rerank, &ncands);

	if (ncands == 0)
		return false;

	qs->reranked = vs_array_reserve(
			qs->memctx,
			qs->reranked,
			&qs->reranked_cap,
			qs->nreranked + ncands,
			sizeof(VsTopKEntry));

	/* The rows are scored into the room past the others, then added. */
	VsTopKEntry *scored	 = qs->reranked + qs->nreranked;
	uint32_t	 nscored = ncands;

	if (qs->rerank)
	{
		/* A single pull can skip many batches. Release detoasted vectors
		 * and other storage scratch after each attempt. */
		VsMemCtx caller = vs_memctx_switch(qs->rerank_ctx);

		nscored = vs_storage_rerank(
				qs->index->posting_storage,
				qs->query,
				qs->index->dim,
				cands,
				ncands,
				scored);
		vs_memctx_switch(caller);
		vs_memctx_reset(qs->rerank_ctx);
	}
	else
		memcpy(scored, cands, (size_t)ncands * sizeof(VsTopKEntry));

	/* A late candidate can be closer than a row already returned. Such
	 * rows cannot join the ordered scan. Keep ties across refills. */
	Distance last_distance = qs->reranked_is_heap && qs->batch_len > 0
								   ? qs->batch[qs->batch_len - 1].distance
								   : -INFINITY;

	for (uint32_t i = 0; i < nscored; i++)
	{
		if (isnan(scored[i].distance) || scored[i].distance < last_distance)
			continue;
		if (qs->reranked_is_heap)
			vs_topk_entries_heap_push(qs->reranked, qs->nreranked, scored[i]);
		else
			qs->reranked[qs->nreranked] = scored[i];
		qs->nreranked++;
	}

	qs->rows_reranked += ncands;
	return true;
}

/* Set the rows that go out next. */
static void
set_batch(PrismQueryState *qs, const VsTopKEntry *rows, uint32_t nrows)
{
	qs->batch = vs_array_reserve(
			qs->memctx, qs->batch, &qs->batch_cap, nrows, sizeof(VsTopKEntry));
	/* A query with no rows has no arrays to copy between. */
	if (nrows > 0)
		memcpy(qs->batch, rows, (size_t)nrows * sizeof(VsTopKEntry));

	/* No row has a distance to an undefined query. Set after the rows
	 * were ordered, which needs real distances. */
	if (qs->query_undefined)
		for (uint32_t i = 0; i < nrows; i++)
			qs->batch[i].distance = NAN;

	qs->batch_len  = nrows;
	qs->batch_next = 0;
}

/*
 * Make the first batch, the query's top-k, from the nearest reranked
 * rows. With keep_ties it also takes the rows tied with its last one.
 *
 * Only the batch is sorted. The other reranked rows are left in no order,
 * because a query that ends with this batch never looks at them.
 */
static void
fill_first_batch(PrismQueryState *qs, bool keep_ties)
{
	VsTopKEntry *rows	= qs->reranked;
	uint32_t	 nrows	= qs->nreranked;
	uint32_t	 nbatch = vs_topk_entries_sort_nearest(rows, nrows, qs->k);

	if (keep_ties && nbatch > 0)
	{
		Distance last = rows[nbatch - 1].distance;

		for (uint32_t i = nbatch; i < nrows; i++)
		{
			if (rows[i].distance != last)
				continue;

			VsTopKEntry tied = rows[i];

			rows[i]		   = rows[nbatch];
			rows[nbatch++] = tied;
		}

		/* Put the whole tied run in id order, as a later batch has it. */
		uint32_t run = nbatch - 1;

		while (run > 0 && rows[run - 1].distance == last)
			run--;
		vs_topk_entries_sort_nearest(rows + run, nbatch - run, nbatch - run);
	}

	set_batch(qs, rows, nbatch);

	qs->nreranked -= nbatch;
	if (qs->nreranked > 0)
		memmove(rows,
				rows + nbatch,
				(size_t)qs->nreranked * sizeof(VsTopKEntry));
}

/*
 * Take the next k nearest rows from the reranked heap. With keep_ties,
 * also take every row tied with the kth distance.
 */
static void
fill_batch_from_heap(PrismQueryState *qs)
{
	uint32_t n = 0;

	while (qs->nreranked > 0)
	{
		bool tied = qs->keep_ties && n > 0 &&
					qs->reranked[0].distance == qs->batch[n - 1].distance;

		if (n >= qs->k && !tied)
			break;

		qs->batch = vs_array_reserve(
				qs->memctx,
				qs->batch,
				&qs->batch_cap,
				n + 1,
				sizeof(VsTopKEntry));
		qs->batch[n++] = vs_topk_entries_heap_pop(qs->reranked, qs->nreranked);
		qs->nreranked--;
	}

	if (qs->query_undefined)
		for (uint32_t i = 0; i < n; i++)
			qs->batch[i].distance = NAN;

	qs->batch_len  = n;
	qs->batch_next = 0;
}

uint32_t
prism_query_route(
		PrismQueryState			 *qs,
		const float				 *query,
		uint32_t				  nprobe,
		VsDistanceMode			  mode,
		PrismCentroidSearchStats *beam_stats)
{
	if (nprobe > qs->max_nprobe)
		nprobe = qs->max_nprobe;

	PrismCentroidSearchStats  local = {0};
	PrismCentroidSearchStats *bs	= beam_stats ? beam_stats : &local;

	const float *qvec  = prepare_query(qs, query);
	uint64_t	 t_rot = prism_query_now_ns();
	vs_rabitq_rotate(qs->index->params, qvec, qs->pt_query);
	bs->rotation_ns = prism_query_now_ns() - t_rot;

	return search_centroids(qs, qvec, nprobe, mode, bs);
}

/* Cap on the rerank candidate pool (prism.rerank_pool). Candidates are
 * sorted by approximate distance, so capping keeps the most promising
 * ones and bounds the exact-distance heap fetches. 0 (default) resolves
 * to an automatic cap of max(3 * k * nprobe^0.15, candidate-buffer count
 * / 8): the buffer population directly measures estimate noise, so the
 * nprobe-scaled floor (fit against rekall's cohere-1m recall-vs-pool
 * sweep: the pool needed to keep the rerank-induced recall deficit under
 * 0.1% relative to an unbounded pool, at nprobe in {10,20,40,80,160},
 * power-law-fits to 30 * nprobe^0.15 for k=10) grows further when noisy
 * estimates flood the buffer and ranking into just that floor would
 * silently cap recall far below what the probed clusters contain. A
 * flat 16 * k floor (this formula's predecessor) was measured
 * recall-neutral, but oversized at every nprobe on that sweep -- e.g.
 * 2-4x more pool than needed below nprobe=80, wasting rerank work
 * without buying recall. -1 disables the cap entirely; positive values
 * apply to each rerank. The effective cap is never below k. */
#define PRISM_RERANK_POOL_AUTO_COEFF 3.0
#define PRISM_RERANK_POOL_AUTO_EXP	 0.15

static int32_t g_rerank_pool = 0;

void
prism_query_set_rerank_pool(int32_t n)
{
	g_rerank_pool = n;
}

/*
 * Calculates the size of the rerank pool from k, the number of neighbours
 * the query will return, and nprobe, the number of posting lists it will
 * scan -- as far as that can be known without running the scan.
 *
 * A return of 0 means the pool is uncapped and every scored row is
 * reranked, so 0 is the widest possible pool and not the narrowest.
 * Callers that price the pool have to special-case it.
 *
 * Shared with the cost model, which has to price the fetches the scan will
 * actually make. The scan adds one term this cannot: a floor at an eighth of
 * the candidate buffer, which measures estimate noise and so does not exist
 * until the clusters have been scanned.
 */
uint32_t
prism_query_rerank_pool_estimate(uint32_t k, uint32_t nprobe)
{
	if (g_rerank_pool < 0)
		return 0; /* uncapped: every survivor is reranked */

	if (g_rerank_pool > 0)
	{
		uint32_t pool = (uint32_t)g_rerank_pool;

		return pool < k ? k : pool;
	}

	double auto_floor = PRISM_RERANK_POOL_AUTO_COEFF * (double)k *
						pow((double)nprobe, PRISM_RERANK_POOL_AUTO_EXP);
	uint32_t pool = (uint32_t)(auto_floor + 0.5);

	return pool < k ? k : pool;
}

/* Route, scan the posting lists and rerank, leaving the result in qs. */
static void
run_query(
		PrismQueryState *qs,
		const float		*query,
		uint32_t		 k,
		uint32_t		 nprobe,
		VsDistanceMode	 mode,
		bool			 rerank,
		bool			 keep_ties,
		PrismQueryStats *stats)
{
	if (k > qs->max_k)
		k = qs->max_k;
	if (nprobe > qs->max_nprobe)
		nprobe = qs->max_nprobe;

	/* reset_to_k also (re)sizes the heap when k grows between queries —
	 * resetting first and assigning k afterwards left the heap sized for
	 * the previous k. */
	vs_topk_reset_to_k(&qs->topk, k);

	/*
	 * Only the rerank can tell a real tie from two estimates that happen
	 * to meet, so without it the result is cut to k whatever the caller
	 * asked for. Collecting a run nobody will read would buffer every
	 * equal-distance posting for nothing.
	 */
	VsStorage *ps			= qs->index->posting_storage;
	bool	   can_rerank	= rerank && ps != NULL && ps->ops->rerank != NULL;
	bool	   collect_ties = keep_ties && can_rerank;

	/*
	 * The run has to survive the cluster scan to reach the rerank: a
	 * zero error bound puts tied rows exactly on the threshold.
	 *
	 * This is where the memory goes unbounded. Every tied row is
	 * buffered, so a query over many duplicate vectors holds the whole
	 * run, and neither work_mem nor prism.rerank_pool limits that --
	 * the first sizes k, the second caps only what is reranked.
	 *
	 * Bounding it properly means not buffering the run at all: scan
	 * strictly to find the k-th distance, then make a second pass that
	 * emits rows at that distance one at a time. Rows equal on distance
	 * need no comparing, so that pass needs no buffer. Not done here.
	 */
	qs->topk.keep_ties = collect_ties;

	/* Probe expansion: route extra leaf candidates so phase A of
	 * scan_clusters can pick the best `nprobe` by exact centroid
	 * distance. n_route == nprobe (expand == 1, no expansion) keeps
	 * the classic single-phase behavior. Skipped entirely when the
	 * centroid pages are exact (float/half): the beam distances are
	 * already exact, so there is no ordering noise to correct. */
	uint32_t n_route = prism_query_routed_clusters(
			nprobe, qs->max_nprobe, qs->index->centroid_format);

	uint64_t t0 = prism_query_now_ns();

	PrismCentroidSearchStats beam_stats = {0};
	uint32_t				 ncentroids =
			prism_query_route(qs, query, n_route, mode, &beam_stats);

	const float *qvec = prepared_query(qs, query);

	uint64_t t1 = prism_query_now_ns();

	/*
	 * The probed heads are chosen and their centroid pages released, but none
	 * of the lists has been opened yet. A concurrent split can replace and
	 * retire a head in this window, which is why the old chain stays readable
	 * until no snapshot can reach it; an isolation test pauses here to hold a
	 * head across exactly that.
	 */
	VS_INJECTION_POINT("prism-scan-routed");

	scan_clusters(
			qs, qs->beam_results, ncentroids, nprobe, mode, &qs->topk, stats);

	/* Rerank-pool cap: the first `pool` candidates by approximate
	 * distance are the most promising; see prism_query_set_rerank_pool.
	 *
	 * The automatic cap also scales with the candidate-buffer
	 * population, which directly measures estimate noise: accurate
	 * estimates keep the threshold at the nprobe-scaled floor above,
	 * while noisy estimates (low dimension, wide norm spread) flood
	 * the buffer -- and then ranking into just that floor is
	 * meaningless, silently capping recall well below what the probed
	 * clusters contain. 1/8th of the buffer restores the recall
	 * ceiling at a rerank cost proportionate to the observed noise. */
	uint32_t pool = prism_query_rerank_pool_estimate(k, nprobe);

	/*
	 * The noise term needs the candidate population, which exists only now
	 * that the clusters have been scanned -- so it cannot be part of the
	 * shared estimate the planner uses.
	 */
	if (g_rerank_pool == 0 && pool < qs->topk.cand_count / 8)
		pool = qs->topk.cand_count / 8;
	if (pool > 0 && pool < k)
		pool = k;

	/*
	 * Every scored row that the error bounds leave within the top-k
	 * threshold goes to the store. That includes the rows of the top-k
	 * itself, which is not known until the nearest of them are reranked.
	 * The store works on the top-k's own buffer, so nothing is copied.
	 */
	uint32_t	 nscored;
	VsTopKEntry *scored = vs_topk_survivors(&qs->topk, &nscored);

	prism_candidate_store_reset(qs->store);
	prism_candidate_store_put(qs->store, scored, nscored);

	uint64_t t2 = prism_query_now_ns();

	/* Later reranks read the query, so it has to outlive the caller's. */
	if (qvec != qs->query_buf)
		memcpy(qs->query_buf, qvec, qs->index->dim * sizeof(float));
	qs->query	  = qs->query_buf;
	qs->k		  = k;
	qs->nprobe	  = nprobe;
	qs->rerank	  = can_rerank;
	qs->keep_ties = collect_ties;
	qs->pool	  = pool;
	/* A pool the user set bounds every rerank, so only the automatic
	 * one grows. */
	qs->refill_rows		 = g_rerank_pool == 0 ? PRISM_REFILL_MIN_ROWS : 0;
	qs->nreranked		 = 0;
	qs->reranked_is_heap = false;
	qs->rows_reranked	 = 0;
	qs->rerank_ns		 = 0;

	/* A rerank leaves out rows that are gone, so more are taken until
	 * the first batch has its k rows or the store has none left. */
	bool store_has_rows = rerank_from_store(qs, pool > 0 ? pool : UINT32_MAX);

	while (store_has_rows && qs->nreranked < k)
		store_has_rows = rerank_from_store(qs, k - qs->nreranked);

	fill_first_batch(qs, collect_ties);
	qs->nresults = qs->batch_len;

#ifndef NDEBUG
	for (uint32_t i = 0; i < qs->nresults; i++)
		for (uint32_t j = i + 1; j < qs->nresults; j++)
			if (qs->batch[i].id == qs->batch[j].id)
				vs_warn(VS_EXTENSION_NAME ": duplicate result at positions "
										  "%u and %u",
						i,
						j);
#endif

	uint64_t t3 = prism_query_now_ns();

	qs->rerank_ns = t3 - t2;

	/* Routing-quality diagnostic: deepest probe rank contributing a final
	 * top-k result. Low values (relative to nprobe) => over-probing; values
	 * near nprobe => neighbors genuinely routed deep (mis-routing). */
	uint32_t max_rank = 0;
	for (uint32_t i = 0; i < qs->nresults; i++)
	{
		uint32_t r = qs->batch[i].src;
		if (r > max_rank)
			max_rank = r;
	}

	if (stats != NULL)
	{
		/* clusters_scanned is set by scan_clusters (actual count). */
		stats->max_contrib_rank	   = max_rank;
		stats->centroid_pages_read = beam_stats.pages_read;
		stats->centroid_ns		   = t1 - t0;
		stats->posting_ns		   = t2 - t1;
		stats->rerank_ns		   = t3 - t2;
		stats->rotation_ns		   = beam_stats.rotation_ns;
	}
}

void
prism_query_begin(
		PrismQueryState *qs,
		const float		*query,
		uint32_t		 k,
		uint32_t		 nprobe,
		VsDistanceMode	 mode,
		bool			 rerank,
		bool			 keep_ties,
		PrismQueryStats *stats)
{
	run_query(qs, query, k, nprobe, mode, rerank, keep_ties, stats);
}

/*
 * Carry the query on past a batch that has been returned in full.
 *
 * prism_query_next calls this when the executor wants another row and
 * the batch has none left. It reranks more rows from the store, so that
 * the next batch again has about a pool of reranked rows to choose from,
 * and then makes that batch from the nearest of them. Returns false when
 * the query has no rows left.
 *
 * A rerank fetches from the heap, so with the automatic pool it takes a
 * good number of rows at once, and more each time while the query keeps
 * being pulled.
 */
static bool
continue_past_batch(PrismQueryState *qs)
{
	uint64_t started		= prism_query_now_ns();
	bool	 store_has_rows = true;

	if (!qs->reranked_is_heap)
	{
		vs_topk_entries_heapify(qs->reranked, qs->nreranked);
		qs->reranked_is_heap = true;
	}

	/* A refill can be invisible or below the last distance. Leave room
	 * for a full refill even when only a few rows are missing. */
	uint32_t target = qs->pool;
	if (target > 0 && target - qs->k < qs->k)
		target = 2 * qs->k;

	do
	{
		if (qs->nreranked >= target)
			break;

		uint32_t nrows = target - qs->nreranked;
		if (nrows > qs->pool)
			nrows = qs->pool;

		if (qs->refill_rows > 0)
		{
			if (nrows < qs->refill_rows)
				nrows = qs->refill_rows;
			if (qs->refill_rows < PRISM_REFILL_MAX_ROWS)
				qs->refill_rows *= 2;
		}

		store_has_rows = rerank_from_store(qs, nrows);
	} while (qs->nreranked < qs->k && store_has_rows);

	fill_batch_from_heap(qs);
	qs->rerank_ns += prism_query_now_ns() - started;
	return qs->batch_len > 0;
}

bool
prism_query_next(PrismQueryState *qs, PrismQueryRow *row)
{
	if (qs->batch_next == qs->batch_len && !continue_past_batch(qs))
		return false;

	const VsTopKEntry *next = &qs->batch[qs->batch_next++];

	row->tid	  = prism_posting_decode_tid(next->id);
	row->distance = next->distance;
	return true;
}

void
prism_query_end(PrismQueryState *qs)
{
	prism_candidate_store_reset(qs->store);
	qs->nreranked  = 0;
	qs->batch_len  = 0;
	qs->batch_next = 0;
	qs->nresults   = 0;
}

uint32_t
prism_query_execute(
		PrismQueryState *qs,
		const float		*query,
		uint32_t		 k,
		uint32_t		 nprobe,
		VsDistanceMode	 mode,
		bool			 rerank,
		bool			 keep_ties,
		PrismQueryStats *stats)
{
	prism_query_begin(qs, query, k, nprobe, mode, rerank, keep_ties, stats);
	return qs->nresults;
}

uint32_t
prism_auto_nprobe(uint32_t nlist)
{
	/* See the header: ~0.5 * sqrt(nlist), floored at 10, capped at
	 * 2048, never above nlist. */
	uint32_t nprobe = (uint32_t)ceil(0.5 * sqrt((double)nlist));
	if (nprobe < 10)
		nprobe = 10;
	if (nprobe > 2048)
		nprobe = 2048;
	if (nlist > 0 && nprobe > nlist)
		nprobe = nlist;
	return nprobe;
}
