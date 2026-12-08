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
	qs->probe_dists	  = vs_alloc(max_nprobe * sizeof(float));
	qs->probe_order	  = vs_alloc(max_nprobe * sizeof(uint32_t));
	qs->scanned_heads = vs_alloc(max_nprobe * sizeof(BlockNumber));
	qs->probe_next	  = vs_alloc(max_nprobe * sizeof(BlockNumber));
	/* probe_refs / probe_entries (spilled layout only) are sized on the
	 * first expanded probe set, to the clusters it routed: dim floats per
	 * cluster is the largest buffer a scan state owns, and a query whose
	 * probe set is never expanded has no use for it. */
	qs->probe_refs_max = (uint32_t)(PRISM_PROBE_REFS_MAX_BYTES /
									((size_t)dim * sizeof(float)));

	/* Top-K */
	vs_topk_init(&qs->topk, max_k);

	/* Candidate extraction buffer */
	qs->cand_cap   = max_k * PRISM_QUERY_CAND_PER_K;
	qs->candidates = vs_alloc(qs->cand_cap * sizeof(VsTopKEntry));

	/* Result ordering */
	qs->result_order = vs_alloc(qs->cand_cap * sizeof(uint32_t));
	qs->result_dists = vs_alloc(qs->cand_cap * sizeof(Distance));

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

static const float *
prepare_query(PrismQueryState *qs, const float *query)
{
	if (qs->index->metric != DISTANCE_COSINE)
		return query;

	Dimension dim = qs->index->dim;
	memcpy(qs->query_buf, query, dim * sizeof(float));
	float norm = vs_l2_norm(qs->query_buf, dim);
	if (norm > 0.0f)
		vec32_scale(qs->query_buf, 1.0f / norm, qs->query_buf, dim);
	return qs->query_buf;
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
			.lut_bits	 = idx->fastscan,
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
static uint32_t g_probe_expand_limit = PRISM_PROBE_EXPAND_LIMIT_DEFAULT;

void
prism_query_set_probe_expand(double expand)
{
	g_probe_expand = expand;
}

void
prism_query_set_probe_expand_limit(uint32_t extra)
{
	g_probe_expand_limit = extra;
}

uint32_t
prism_query_probe_expand_limit(void)
{
	return g_probe_expand_limit;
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

	if (n_route > nprobe + g_probe_expand_limit)
		n_route = nprobe + g_probe_expand_limit;
	if (n_route > cap)
		n_route = cap;
	if (n_route < nprobe)
		n_route = nprobe;

	return n_route;
}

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

/*
 * Adaptive probing (prism.probe_patience). A query whose neighbours sit in
 * the nearest few lists gains nothing from the rest of its nprobe budget,
 * while one whose neighbours are scattered needs all of it. The scan
 * therefore stops once a run of lists has gone by without improving the
 * top-k: longer than max(patience_min, patience * rank of the last list
 * that improved it). 0 turns it off and every query scans nprobe lists.
 */
static double g_probe_patience	   = 0.0;
static int32_t g_probe_patience_min = 0;

void
prism_query_set_probe_patience(double patience)
{
	g_probe_patience = patience;
}

void
prism_query_set_probe_patience_min(int32_t min_lists)
{
	g_probe_patience_min = min_lists;
}

/* Lists a scan with adaptive probing reads before it may stop. */
static uint32_t
probe_patience_floor(uint32_t nprobe)
{
	if (g_probe_patience_min > 0)
		return (uint32_t)g_probe_patience_min;

	uint32_t floor_lists = nprobe / PRISM_PROBE_PATIENCE_AUTO_DIV;

	return floor_lists < PRISM_PROBE_PATIENCE_FLOOR
				   ? PRISM_PROBE_PATIENCE_FLOOR
				   : floor_lists;
}

/* Progress of one query's posting scan across its routing stages. */
typedef struct ProbeProgress
{
	bool	 adaptive;
	uint32_t patience_floor;
	uint32_t scanned;	   /* lists scanned so far */
	uint32_t last_improve; /* rank of the last list that improved the top-k */
	bool	 stopped;	   /* patience ran out */
} ProbeProgress;

/* Lists the scan reads ahead of the one it is scoring, and the pages it
 * assumes a list's run holds before it has measured any. */
#define PRISM_READAHEAD_LISTS		  64
#define PRISM_READAHEAD_RUN_PAGES	  8
#define PRISM_READAHEAD_MAX_RUN_PAGES 64

static inline uint32_t
visited_slot(const PrismQueryState *qs, BlockNumber head)
{
	return (uint32_t)(((uint64_t)head * UINT64_C(0x9E3779B97F4A7C15)) >> 32) &
		   qs->visited_mask;
}

static inline bool
probe_visited(const PrismQueryState *qs, BlockNumber head)
{
	if (qs->visited_count == 0)
		return false;

	for (uint32_t i = visited_slot(qs, head);; i = (i + 1) & qs->visited_mask)
	{
		if (qs->visited[i] == head)
			return true;
		if (qs->visited[i] == InvalidBlockNumber)
			return false;
	}
}

/* Index the heads scanned so far, so that the next stage skips them. */
static void
probe_visited_rebuild(PrismQueryState *qs, uint32_t nscanned)
{
	if (qs->visited == NULL)
	{
		uint32_t slots = 16;

		while (slots < 2 * qs->max_nprobe)
			slots *= 2;

		VsMemCtx caller_ctx = vs_memctx_switch(qs->memctx);

		qs->visited		 = vs_alloc(slots * sizeof(BlockNumber));
		qs->visited_mask = slots - 1;
		vs_memctx_switch(caller_ctx);
	}

	memset(qs->visited, 0xFF, ((size_t)qs->visited_mask + 1) * sizeof(BlockNumber));
	for (uint32_t s = 0; s < nscanned; s++)
	{
		uint32_t i = visited_slot(qs, qs->scanned_heads[s]);

		while (qs->visited[i] != InvalidBlockNumber)
			i = (i + 1) & qs->visited_mask;
		qs->visited[i] = qs->scanned_heads[s];
	}
	qs->visited_count = nscanned;
}

/*
 * Scan routed posting lists into topk until `scan_limit` lists have been
 * scanned in total, the routed set runs out, or patience does. Lists an
 * earlier stage scanned are skipped.
 */
static void
scan_clusters(
		PrismQueryState			  *qs,
		const PrismCentroidResult *beam_results,
		uint32_t				   n_results,
		uint32_t				   scan_limit,
		VsDistanceMode			   mode,
		VsTopK					  *topk,
		ProbeProgress			  *progress,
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

		if (head == InvalidBlockNumber || probe_visited(qs, head))
			continue;
		vs_storage_prefetch(qs->pscan.storage, head);
		/* A spilled list's reference pages follow its head in the bulk-built
		 * region; a split-created list has them wherever the split appended,
		 * so for it this warms a page the gather may not read. */
		for (uint32_t r = 1; r < ref_pages; r++)
			vs_storage_prefetch(qs->pscan.storage, head + r);
	}

	/*
	 * Phase A (only when the probe set was expanded): re-rank the routed
	 * clusters by EXACT query-centroid distance. The beam's RaBitQ
	 * distances are 1-bit estimates whose noise scrambles the probe
	 * order; each cluster's first posting page stores the full-precision
	 * rotated centroid, so one page read + one O(dim) distance per
	 * candidate recovers the true order. Only the best `scan_limit`
	 * clusters are then scanned.
	 */
	const uint32_t *order = NULL;

	if (n_results > scan_limit)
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
			if (ph == InvalidBlockNumber || probe_visited(qs, ph))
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
	}

	uint32_t total_pages   = 0;
	uint32_t total_skipped = 0;
	uint32_t total_entries = 0;

	/*
	 * Read-ahead. The bulk build writes a list's continuation pages as one
	 * run, apart from its head, and the re-rank above noted where each run
	 * starts. Advising the kernel of the runs of the next few lists lets
	 * their reads overlap with scoring instead of each page stalling the
	 * scan in turn. A run's length is not known ahead of reading it, so it
	 * is taken from the lists scanned so far.
	 */
	uint32_t ahead		= 0; /* next position in order[] to read ahead */
	uint32_t run_pages	= PRISM_READAHEAD_RUN_PAGES;
	uint32_t run_lists	= 0;
	uint32_t run_total	= 0;

	for (uint32_t r = 0; r < n_results && progress->scanned < scan_limit; r++)
	{
		uint32_t	j  = order ? order[r] : r;
		BlockNumber ph = beam_results[j].posting_head;

		if (order != NULL)
		{
			uint32_t budget = scan_limit - progress->scanned;
			uint32_t until	= r + (budget < PRISM_READAHEAD_LISTS
										   ? budget
										   : PRISM_READAHEAD_LISTS);

			if (until > n_results)
				until = n_results;
			if (ahead < r)
				ahead = r;
			for (; ahead < until; ahead++)
			{
				uint32_t a = order[ahead];

				if (!probe_visited(qs, beam_results[a].posting_head))
					vs_storage_prefetch_range(
							qs->pscan.storage, qs->probe_next[a], run_pages);
			}
		}

		if (ph == InvalidBlockNumber || probe_visited(qs, ph))
			continue;

		/* Scanning this list gives the start of the next one time to
		 * arrive from memory. */
		if (r + 1 < n_results)
		{
			uint32_t n = order ? order[r + 1] : r + 1;

			if (order != NULL && n < qs->probe_refs_cap && qs->pscan.spilled)
				vs_storage_touch(qs->pscan.storage, qs->probe_entries[n]);
			else
			{
				vs_storage_touch(
						qs->pscan.storage, beam_results[n].posting_head);
				if (order != NULL)
					vs_storage_touch(qs->pscan.storage, qs->probe_next[n]);
			}
		}

		/* Diagnostic: stamp candidates inserted while scanning this cluster
		 * with its scan rank (the position in the exact-re-ranked probe
		 * order, not the beam index j), so the deepest contributing rank
		 * measures how many probed clusters the query actually needed. */
		uint32_t rank = progress->scanned;
		topk->cur_src = rank;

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

		prism_posting_scan_cluster(&qs->pscan, topk);
		total_pages += qs->pscan.pages_read;
		total_skipped += qs->pscan.pages_skipped;
		total_entries += qs->pscan.entries_scanned;
		prism_posting_scan_end_cluster(&qs->pscan);
		qs->scanned_heads[progress->scanned++] = ph;

		/* Size the next runs a quarter over the mean seen so far. */
		run_lists++;
		run_total += qs->pscan.pages_read > 0 ? qs->pscan.pages_read - 1 : 0;
		run_pages = (run_total + run_total / 4) / run_lists + 1;
		if (run_pages > PRISM_READAHEAD_MAX_RUN_PAGES)
			run_pages = PRISM_READAHEAD_MAX_RUN_PAGES;

		if (!progress->adaptive)
			continue;

		if (vs_topk_threshold(topk) < threshold_before)
			progress->last_improve = rank;
		else
		{
			double patience = g_probe_patience * (double)progress->last_improve;

			if (patience < (double)progress->patience_floor)
				patience = (double)progress->patience_floor;
			if ((double)(rank - progress->last_improve) > patience)
			{
				progress->stopped = true;
				break;
			}
		}
	}

	qs->pscan.storage = NULL;

	if (stats != NULL)
	{
		stats->clusters_scanned = progress->scanned;
		stats->posting_pages_read += total_pages;
		stats->posting_pages_skipped += total_skipped;
		stats->posting_entries_scanned += total_entries;
	}
}

static uint32_t
extract_candidates(PrismQueryState *qs, uint32_t cap)
{
	if (qs->topk.cand_count > qs->cand_cap)
	{
		/* Grow geometrically so a run of gradually larger queries does
		 * not realloc+copy on every step to the high-water mark. */
		uint32_t want = qs->cand_cap * 2;
		if (want < qs->topk.cand_count)
			want = qs->topk.cand_count;
		qs->cand_cap = want;
		qs->candidates =
				vs_realloc(qs->candidates, qs->cand_cap * sizeof(VsTopKEntry));
		qs->result_order =
				vs_realloc(qs->result_order, qs->cand_cap * sizeof(uint32_t));
		qs->result_dists =
				vs_realloc(qs->result_dists, qs->cand_cap * sizeof(Distance));
	}

	uint32_t ncands;
	vs_topk_extract_sorted_capped(&qs->topk, qs->candidates, &ncands, cap);
	qs->ncandidates = ncands;
	return ncands;
}

/* Monotonic nanosecond clock for per-phase query instrumentation. */
static inline uint64_t
prism_query_now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * VS_NS_PER_SEC + (uint64_t)ts.tv_nsec;
}

/*
 * Rerank pruning (prism.rerank_prune). The pool is ordered by estimated
 * distance, so its head almost always holds most of the answer. Reranking
 * the head first gives an exact k-th distance, and the rest of the pool is
 * then reranked only where an estimate less its error bound, scaled by this
 * factor, could still beat it. 0 reranks the whole pool in one pass.
 */
static double g_rerank_prune = 0.0;

void
prism_query_set_rerank_prune(double scale)
{
	g_rerank_prune = scale;
}

/* Candidates the first pass reranks, per result asked for. */
#define PRISM_RERANK_HEAD_PER_K 2

static bool
rerank_in_two_passes(
		PrismQueryState *qs,
		VsStorage		*ps,
		const float		*qvec,
		uint32_t		 ncands,
		uint32_t		 k,
		bool			 collect_ties)
{
	uint32_t head = PRISM_RERANK_HEAD_PER_K * k;
	float	 to_estimate;

	/* An exact distance in the units of the estimates. */
	if (qs->index->metric == DISTANCE_L2)
		to_estimate = 1.0f;
	else if (qs->index->metric == DISTANCE_COSINE)
		to_estimate = 2.0f;
	else
		return false;

	if (g_rerank_prune <= 0.0 || collect_ties || ncands <= head)
		return false;

	Dimension dim = qs->index->dim;
	uint32_t  n1  = vs_storage_rerank(
			 ps,
			 qvec,
			 dim,
			 qs->candidates,
			 head,
			 k,
			 false,
			 qs->result_order,
			 qs->result_dists);

	if (n1 > k)
		n1 = k;

	/* Without k exact results nothing bounds the rest. */
	Distance bound = n1 == k ? qs->result_dists[k - 1] * to_estimate : FLT_MAX;
	float	 scale = (float)g_rerank_prune;
	uint32_t ntail = 0;

	for (uint32_t i = head; i < ncands; i++)
	{
		const VsTopKEntry *c = &qs->candidates[i];

		if (c->distance - scale * c->error < bound)
			qs->candidates[head + ntail++] = *c;
	}

	if (ntail == 0)
	{
		qs->nresults = n1;
		return true;
	}

	uint32_t *order2 = vs_alloc(ntail * sizeof(uint32_t));
	Distance *dists2 = vs_alloc(ntail * sizeof(Distance));
	uint32_t *order1 = vs_alloc(k * sizeof(uint32_t));
	Distance *dists1 = vs_alloc(k * sizeof(Distance));
	uint32_t  n2	 = vs_storage_rerank(
			 ps,
			 qvec,
			 dim,
			 qs->candidates + head,
			 ntail,
			 k,
			 false,
			 order2,
			 dists2);

	if (n2 > k)
		n2 = k;
	memcpy(order1, qs->result_order, n1 * sizeof(uint32_t));
	memcpy(dists1, qs->result_dists, n1 * sizeof(Distance));

	/* Merge the two sorted result lists. */
	uint32_t a = 0, b = 0, n = 0;

	while (n < k && (a < n1 || b < n2))
	{
		if (b == n2 || (a < n1 && dists1[a] <= dists2[b]))
		{
			qs->result_order[n] = order1[a];
			qs->result_dists[n] = dists1[a++];
		}
		else
		{
			qs->result_order[n] = head + order2[b];
			qs->result_dists[n] = dists2[b++];
		}
		n++;
	}
	qs->nresults = n;

	vs_free(order2);
	vs_free(dists2);
	vs_free(order1);
	vs_free(dists1);
	return true;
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
 * are absolute. The effective cap is never below k, so a cap can never
 * truncate the result set. */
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
 * A return of 0 means the pool is uncapped: it is the value
 * vs_topk_extract_sorted_capped reads as "keep every survivor", so 0 is
 * the widest possible pool and not the narrowest. Callers that price the
 * pool have to special-case it.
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

	if (stats != NULL)
	{
		stats->posting_pages_read	   = 0;
		stats->posting_pages_skipped   = 0;
		stats->posting_entries_scanned = 0;
	}

	ProbeProgress progress = {
			.adaptive		= g_probe_patience > 0.0,
			.patience_floor = probe_patience_floor(nprobe),
	};

	/*
	 * Adaptive probing routes in stages, doubling the routed set while
	 * patience holds, so a query that stops early does not pay to route and
	 * rank its whole nprobe budget. No stop is possible before the floor,
	 * which makes twice the floor the smallest stage worth routing.
	 */
	uint32_t stage = nprobe;

	if (progress.adaptive && 2 * progress.patience_floor < nprobe)
		stage = 2 * progress.patience_floor;

	qs->visited_count					= 0;
	PrismCentroidSearchStats beam_stats = {0};
	uint64_t				 route_ns	= 0;
	uint64_t				 scan_ns	= 0;
	const float				*qvec		= query;

	for (;;)
	{
		/* Probe expansion: route extra leaf candidates so phase A of
		 * scan_clusters can pick the best `stage` by exact centroid
		 * distance. n_route == stage (expand == 1, no expansion) keeps
		 * the classic single-phase behavior. Skipped entirely when the
		 * centroid pages are exact (float/half): the beam distances are
		 * already exact, so there is no ordering noise to correct. */
		uint32_t n_route = prism_query_routed_clusters(
				stage, qs->max_nprobe, qs->index->centroid_format);

		uint64_t t0 = prism_query_now_ns();

		/* Only the first stage prepares and rotates the query. */
		PrismCentroidSearchStats stage_stats = {0};
		uint32_t				 ncentroids	 = progress.scanned == 0
			? prism_query_route(qs, query, n_route, mode, &stage_stats)
			: search_centroids(qs, qvec, n_route, mode, &stage_stats);

		beam_stats.pages_read += stage_stats.pages_read;
		beam_stats.rotation_ns += stage_stats.rotation_ns;

		/* prism_query_route already normalized the query into qs->query_buf
		 * (for cosine) via prepare_query; reuse it for the rerank below
		 * instead of re-normalizing (a redundant O(dim) memcpy+norm+scale
		 * per query). For non-cosine metrics prepare_query is a no-op and
		 * returns the raw query. */
		if (qs->index->metric == DISTANCE_COSINE)
			qvec = qs->query_buf;

		uint64_t t1 = prism_query_now_ns();

		/*
		 * The probed heads are chosen and their centroid pages released, but
		 * none of the lists has been opened yet. A concurrent split can
		 * replace and retire a head in this window, which is why the old
		 * chain stays readable until no snapshot can reach it; an isolation
		 * test pauses here to hold a head across exactly that.
		 */
		VS_INJECTION_POINT("prism-scan-routed");

		scan_clusters(
				qs,
				qs->beam_results,
				ncentroids,
				stage,
				mode,
				&qs->topk,
				&progress,
				stats);

		route_ns += t1 - t0;
		scan_ns += prism_query_now_ns() - t1;

		/* A stage that came up short has no more lists to offer: the beam
		 * reaches fewer than it was asked for. */
		if (progress.stopped || stage >= nprobe || progress.scanned < stage)
			break;

		stage = stage > nprobe / 2 ? nprobe : stage * 2;
		probe_visited_rebuild(qs, progress.scanned);
	}

	uint64_t t2 = prism_query_now_ns();

	/* Rerank-pool cap: the first `pool` candidates by approximate
	 * distance are the most promising; see prism_query_set_rerank_pool.
	 * Resolved before extraction so the extract can select the capped
	 * prefix instead of fully sorting an unbounded survivor set.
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

	uint32_t ncands = extract_candidates(qs, pool);

	scan_ns += prism_query_now_ns() - t2;
	t2 = prism_query_now_ns();

	/* Rerank with exact distances if enabled and storage supports it */
	if (can_rerank && ncands > 0 &&
		rerank_in_two_passes(qs, ps, qvec, ncands, k, collect_ties))
	{
		/* qs->nresults is set */
	}
	else if (can_rerank && ncands > 0)
	{
		qs->nresults = vs_storage_rerank(
				ps,
				qvec,
				qs->index->dim,
				qs->candidates,
				ncands,
				k,
				collect_ties,
				qs->result_order,
				qs->result_dists);
		/*
		 * A rerank returns the survivors of its own threshold, which can
		 * exceed k where candidates tie at the k-th distance. Under
		 * keep_ties that run is the point: the caller breaks the tie on
		 * a column the index cannot see, and can only order rows it is
		 * given. Otherwise nothing above can use them, so clamp.
		 */
		if (!collect_ties && qs->nresults > k)
			qs->nresults = k;
	}
	else
	{
		qs->nresults = ncands < k ? ncands : k;
		for (uint32_t i = 0; i < qs->nresults; i++)
		{
			qs->result_order[i] = i;
			qs->result_dists[i] = qs->candidates[i].distance;
		}
	}

#ifndef NDEBUG
	for (uint32_t i = 0; i < qs->nresults; i++)
	{
		uint64_t id_i = qs->candidates[qs->result_order[i]].id;
		for (uint32_t j = i + 1; j < qs->nresults; j++)
			if (id_i == qs->candidates[qs->result_order[j]].id)
				vs_warn(VS_EXTENSION_NAME ": duplicate result at positions "
										  "%u and %u",
						i,
						j);
	}
#endif

	uint64_t t3 = prism_query_now_ns();

	/* Routing-quality diagnostic: deepest probe rank contributing a final
	 * top-k result. Low values (relative to nprobe) => over-probing; values
	 * near nprobe => neighbors genuinely routed deep (mis-routing). */
	uint32_t max_rank = 0;
	for (uint32_t i = 0; i < qs->nresults; i++)
	{
		uint32_t r = qs->candidates[qs->result_order[i]].src;
		if (r > max_rank)
			max_rank = r;
	}

	if (stats != NULL)
	{
		/* clusters_scanned is set by scan_clusters (actual count). */
		stats->max_contrib_rank		= max_rank;
		stats->centroid_pages_read	= beam_stats.pages_read;
		stats->centroid_ns			= route_ns;
		stats->posting_ns			= scan_ns;
		stats->rerank_ns			= t3 - t2;
		stats->rotation_ns			= beam_stats.rotation_ns;
	}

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
