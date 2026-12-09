/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * centroid_search.c - Beam search over centroid tree
 *
 * Implements level-by-level descent through centroid pages using
 * format-aware distance computation. RaBitQ pages use approximate
 * distance with error bounds; float and half pages use exact L2
 * distance (error = 0). Candidate selection uses VsTopK for
 * error-bound-aware pruning.
 */

#include "vs_config.h"

#include <math.h>
#include <string.h>

#include "algo/topk.h"
#include "algo/vecops.h"
#include "core/log.h"
#include "core/memory.h"
#include "index/centroid_search.h"
#include "types/vec16.h"

/* ----------------------------------------------------------------
 * Internal candidate for beam search
 * ---------------------------------------------------------------- */
typedef struct Candidate
{
	BlockNumber		child_blkno; /* next level's page (or posting head) */
	ItemPointerData origin;		 /* (page, entry) this came from */
	Distance		distance;
	Distance		error; /* symmetric error (0 for exact) */
} Candidate;

/* ----------------------------------------------------------------
 * Per-scan scratch (public allocation; see centroid_search.h)
 *
 * Holds the candidate-buffer pair and score-page scratch that beam
 * search previously palloc'd per call. Allocated once at scan setup
 * and reused across all queries on the scan.
 * ---------------------------------------------------------------- */
struct PrismCentroidScratch
{
	/* Owning context, captured at scratch_create: every buffer below
	 * lives here until scratch_free. Beam search runs under whatever
	 * context the caller routes from — during index builds that is a
	 * per-row scratch context reset after every tuple — so any lazy
	 * (re)allocation of a scratch buffer must go to this context, never
	 * to the current one. */
	VsMemCtx   memctx;
	uint32_t   max_per_page; /* size of the f_add..symmetric_scratch arrays */
	Candidate *winners;		 /* nodes kept at the current level */
	uint32_t   winners_cap;
	float	  *f_add;
	float	  *f_rescale;
	Distance  *distances;
	Distance  *lower_bounds;
	float	  *multi_scratch;
	uint32_t  *symmetric_scratch;
	/* Reusable top-K + extraction buffer for select_topk_bounded.
	 * Avoids creating a fresh memctx + ub_heap + ub_ids + candidates
	 * + entries-buf on every beam-search level (was 2 sets of 4 allocs
	 * + 2 memctx creates per query). The VsTopK is initialised once
	 * at scratch_create with the worst-case k; select_topk_bounded
	 * calls vs_topk_reset_to_k() to adjust between levels. */
	VsTopK		 level_topk;
	VsTopKEntry *entries_buf;
	uint32_t	 entries_cap;
	/* Fastscan LUT used by the FASTSCAN centroid format. The LUT only
	 * depends on the query (qstate->transformed), which is constant
	 * for the entire centroid descent — so we build it once per query
	 * and reuse for every FASTSCAN page. fs_lut_valid is cleared at
	 * the start of every beam-search call. */
	uint8_t *fs_lut;
	uint32_t fs_lut_bytes;
	float	 fs_lut_delta;
	float	 fs_lut_bias;
	bool	 fs_lut_valid;
};

/* Grow the winners array to hold `needed` entries. Contents are lost. */
static void
reserve_winners(PrismCentroidScratch *scratch, uint32_t needed)
{
	if (needed <= scratch->winners_cap)
		return;

	uint64_t new_cap = (uint64_t)scratch->winners_cap * 2;
	if (new_cap < needed)
		new_cap = needed;
	if (new_cap > UINT32_MAX)
		new_cap = UINT32_MAX;

	vs_free(scratch->winners);
	scratch->winners =
			vs_memctx_alloc(scratch->memctx, new_cap * sizeof(Candidate));
	scratch->winners_cap = (uint32_t)new_cap;
}

/* The most entries one centroid page holds, whatever its format. */
static uint32_t
max_entries_any_format(Dimension dim)
{
	static const PrismCentroidFormat formats[] = {
			PRISM_CENTROID_FMT_RABITQ,
			PRISM_CENTROID_FMT_FASTSCAN,
			PRISM_CENTROID_FMT_FLOAT,
			PRISM_CENTROID_FMT_HALF,
	};
	uint32_t max_entries = 0;

	for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++)
	{
		uint32_t n = prism_centroid_max_entries_fmt(dim, formats[i]);

		if (n > max_entries)
			max_entries = n;
	}
	return max_entries;
}

PrismCentroidScratch *
prism_centroid_scratch_create(Dimension dim, uint32_t max_beam_width)
{
	uint32_t max_per_page = prism_centroid_max_entries(dim);
	uint32_t max_scored	  = max_entries_any_format(dim);
	uint32_t winners_cap  = max_beam_width > max_per_page ? max_beam_width
														  : max_per_page;

	/* The extract buffer is twice the winners, counted in 32 bits. */
	if (winners_cap > UINT32_MAX / 2)
		return NULL;

	/* The scratch owns a dedicated child context: every buffer —
	 * including later growth, which can run under a caller's per-row
	 * reset context — lives and dies with it, and cleanup is a single
	 * context delete. */
	VsMemCtx ctx =
			vs_memctx_create(vs_memctx_current(), "vs centroid scratch");
	VsMemCtx			  old_ctx = vs_memctx_switch(ctx);
	PrismCentroidScratch *s		  = vs_alloc(sizeof(PrismCentroidScratch));
	if (s == NULL)
	{
		vs_memctx_switch(old_ctx);
		vs_memctx_delete(ctx);
		return NULL;
	}

	s->memctx			 = vs_memctx_current();
	s->max_per_page		 = max_per_page;
	s->winners_cap		 = winners_cap;
	s->winners			 = vs_alloc(winners_cap * sizeof(Candidate));
	s->f_add			 = vs_alloc(max_per_page * sizeof(float));
	s->f_rescale		 = vs_alloc(max_per_page * sizeof(float));
	s->distances		 = vs_alloc(max_scored * sizeof(Distance));
	s->lower_bounds		 = vs_alloc(max_per_page * sizeof(Distance));
	s->multi_scratch	 = vs_alloc(max_per_page * sizeof(float));
	s->symmetric_scratch = vs_alloc(max_per_page * sizeof(uint32_t));

	/* Reusable top-K and extract buffer. Both grow when estimates that
	 * cannot be told apart make a level keep more than it asked for. */
	vs_topk_init(&s->level_topk, winners_cap);
	s->entries_cap = winners_cap * 2;
	s->entries_buf = vs_alloc(s->entries_cap * sizeof(VsTopKEntry));

	/* Fastscan LUT (worst-case hacc size for this dim). Allocated
	 * once and reused for every centroid page scored in the
	 * FASTSCAN format. The LUT depends on the query so it's rebuilt
	 * per page; the buffer is reusable. */
	s->fs_lut_bytes = VS_FASTSCAN_LUT_HACC_BYTES(dim);
	s->fs_lut		= vs_alloc(s->fs_lut_bytes);
	vs_memctx_switch(old_ctx);
	return s;
}

void
prism_centroid_scratch_free(PrismCentroidScratch *s)
{
	if (s == NULL)
		return;
	vs_topk_cleanup(&s->level_topk);
	/* Everything the scratch owns — struct included — lives in its
	 * context; one delete frees it all. */
	vs_memctx_delete(s->memctx);
}

/*
 * Build-time exact-scoring hook: resolve a page's exact-centroid slots,
 * or NULL when the hook is unset, the page lies outside the collected
 * region, or the page carries no internal entries (the leaf level).
 */
static const float *
exact_internal_slots(
		const PrismCentroidSearchState *state,
		BlockNumber						page_blkno,
		Dimension						dim)
{
	const PrismExactInternalCentroids *ex = state->exact_internal;

	if (ex == NULL || page_blkno < ex->base ||
		page_blkno - ex->base >= ex->npages)
		return NULL;

	uint32_t off = ex->page_off[page_blkno - ex->base];
	if (off == PRISM_EXACT_INTERNAL_NONE)
		return NULL;
	return ex->cents + (size_t)off * dim;
}

/* Offer a scored centroid entry to the level's top-K. */
static inline void
offer_candidate(
		VsTopK	   *topk,
		BlockNumber page_blkno,
		uint32_t	page_idx,
		BlockNumber child_blkno,
		Distance	distance,
		Distance	error)
{
	vs_topk_insert_unique_payload(
			topk,
			distance,
			error,
			((uint64_t)page_blkno << 16) | page_idx,
			child_blkno);
}

/* The child page of entry `i` on a centroid page. */
static inline BlockNumber
entry_child(Page page, PrismCentroidFormat fmt, Dimension dim, uint16_t i)
{
	if (fmt == PRISM_CENTROID_FMT_FASTSCAN)
		return prism_centroid_fastscan_group_child(
				(char *)PageGetContents(page),
				i / VS_FASTSCAN_GROUP,
				dim)[i % VS_FASTSCAN_GROUP];

	return prism_centroid_meta(page, i)->child_blkno;
}

/*
 * Offer every entry of a page to the level's top-K, given the distance
 * from the query to each one.
 *
 * The distances are true distances to the stored centroids, not RaBitQ
 * estimates, so the candidates carry no error bound.
 */
static void
offer_page_candidates(
		VsTopK			   *topk,
		Page				page,
		BlockNumber			page_blkno,
		PrismCentroidFormat fmt,
		Dimension			dim,
		uint16_t			count,
		const Distance	   *distances)
{
	for (uint16_t i = 0; i < count; i++)
	{
		BlockNumber child = entry_child(page, fmt, dim, i);

		offer_candidate(topk, page_blkno, i, child, distances[i], 0.0f);
	}
}

/*
 * Score every centroid on a page and offer each one to the level's
 * top-K. Returns the number of entries scored.
 *
 * RaBitQ and fastscan pages are scored as estimates with an error
 * bound. Float and half pages hold the centroids themselves, so their
 * distances are exact.
 */
static uint32_t
score_page(
		const PrismCentroidSearchState *state,
		Page							page,
		BlockNumber						page_blkno,
		Dimension						dim,
		PrismCentroidScratch		   *cs)
{
	VsTopK *topk = &cs->level_topk;

	PrismCentroidPageOpaque *opaque = PRISM_CENTROID_OPAQUE(page);
	uint16_t				 count	= opaque->entry_count;
	PrismCentroidFormat		 fmt	= prism_centroid_page_format(page);

	/* An entry count past what the format fits on a page (corruption, a
	 * truncated write) would overrun the scratch or read past the page. */
	uint32_t max_entries = prism_centroid_max_entries_fmt(dim, fmt);
	if (count > max_entries)
		vs_error(
				VS_EXTENSION_NAME
				": centroid page %u has an invalid entry count (%u > %u); "
				"the index may be corrupted -- REINDEX it",
				page_blkno,
				(unsigned)count,
				max_entries);

	if (count == 0)
		return 0;

	/* Build-time hook: when the build collected this page's exact float
	 * centroids (internal levels only; see PrismExactInternalCentroids), score
	 * them with exact L2 instead of the RaBitQ estimate. The estimated
	 * formats approximate the original-space squared L2 (the rotation is
	 * norm-preserving), so this is the same quantity with the estimate
	 * noise removed (error = 0). Exact formats (FLOAT/HALF) never take
	 * this path — they are exact already, including their metric
	 * handling. */
	if (fmt == PRISM_CENTROID_FMT_RABITQ || fmt == PRISM_CENTROID_FMT_FASTSCAN)
	{
		const float *exact = exact_internal_slots(state, page_blkno, dim);

		if (exact != NULL)
		{
			for (uint16_t i = 0; i < count; i++)
			{
				const float *centroid = exact + (size_t)i * dim;

				cs->distances[i] =
						vs_l2_distance_squared(state->query, centroid, dim);
			}
			offer_page_candidates(
					topk, page, page_blkno, fmt, dim, count, cs->distances);
			return count;
		}
	}

	switch (fmt)
	{
	case PRISM_CENTROID_FMT_RABITQ:
	{
		uint32_t data_size = VS_RABITQ_DATA_SIZE(dim);

		/* Gather f_add/f_rescale in reverse order
		 * (page data grows backward: entry 0 at highest address) */
		for (uint16_t i = 0; i < count; i++)
		{
			const RaBitQData *d =
					prism_centroid_data(page, count - 1 - i, dim);
			cs->f_add[i]	 = d->f_add;
			cs->f_rescale[i] = d->f_rescale;
		}

		/* bits_base = last entry's bits (lowest address) */
		const uint8_t *bits_base =
				prism_centroid_data(page, count - 1, dim)->bits;

		/* Batch distance + error bound computation. With error_scale = 0
		 * (the default) the pruning bounds are multiplied by zero anyway,
		 * so skip computing them entirely: the batch functions take a
		 * NULL lower_bounds and omit the per-entry error derivation (a
		 * divide + sqrt per centroid that also blocks vectorization of
		 * the distance-apply loop). */
		bool	  want_bounds = (state->error_scale != 0.0f);
		Distance *lb		  = want_bounds ? cs->lower_bounds : NULL;

		if (state->qstate->mode == VS_DISTANCE_MODE_SYMMETRIC)
			vs_rabitq_distance_batch_symmetric_with_bound(
					state->qstate,
					cs->f_add,
					cs->f_rescale,
					bits_base,
					data_size,
					count,
					dim,
					cs->distances,
					lb,
					cs->symmetric_scratch);
		else
			vs_rabitq_distance_batch_multi_with_bound(
					state->qstate,
					cs->f_add,
					cs->f_rescale,
					bits_base,
					data_size,
					count,
					dim,
					cs->distances,
					lb,
					cs->multi_scratch);

		/* Build candidates (result j → page entry count-1-j) */
		for (uint16_t j = 0; j < count; j++)
		{
			uint16_t					  page_idx = count - 1 - j;
			const PrismCentroidEntryMeta *meta =
					prism_centroid_meta(page, page_idx);

			Distance error = want_bounds
								   ? state->error_scale * (cs->distances[j] -
														   cs->lower_bounds[j])
								   : 0.0f;

			offer_candidate(
					topk,
					page_blkno,
					page_idx,
					meta->child_blkno,
					cs->distances[j],
					error);
		}
		break;
	}
	case PRISM_CENTROID_FMT_FLOAT:
	{
		/* Hoist query norm out of the inner loop: it depends only on
		 * the query, not the centroid, but was previously recomputed
		 * for every entry (one full norm² per centroid scored). */
		float norm_q = (state->metric == DISTANCE_COSINE)
							 ? vs_l2_norm_squared(state->query, dim)
							 : 0.0f;

		for (uint16_t i = 0; i < count; i++)
		{
			const float *fvec = prism_centroid_float_data(page, i, dim);
			Distance	 dist;

			switch (state->metric)
			{
			case DISTANCE_INNER_PRODUCT:
				dist = -vs_dot_product(state->query, fvec, dim);
				break;
			case DISTANCE_COSINE:
			{
				float dot	 = vs_dot_product(state->query, fvec, dim);
				float norm_v = vs_l2_norm_squared(fvec, dim);
				float denom	 = sqrtf(norm_q * norm_v);
				dist		 = (denom > 0.0f) ? 1.0f - dot / denom : 1.0f;
				break;
			}
			default: /* L2 */
				dist = vs_l2_distance_squared(state->query, fvec, dim);
				break;
			}

			cs->distances[i] = dist;
		}
		offer_page_candidates(
				topk, page, page_blkno, fmt, dim, count, cs->distances);
		break;
	}
	case PRISM_CENTROID_FMT_FASTSCAN:
	{
		/* Fastscan centroid pages: same RaBitQ codes as the RABITQ
		 * format but rearranged into 32-vector groups so we can
		 * score them with vs_fastscan_accumulate (~150 M vec/s on
		 * Graviton 4) instead of the per-vector kernel used by the
		 * RABITQ branch above.
		 *
		 * Layout per group section:
		 *   BlockNumber child_blkno[32]
		 *   float       f_add[32]
		 *   float       f_rescale[32]
		 *   float       f_error[32]
		 *   uint8_t     codes[nsq_pairs*32]
		 *
		 * The LUT depends on the query (and via qstate->transformed,
		 * implicitly on the cluster's centroid for posting scans;
		 * for centroid descent the relevant query state is the
		 * pre-cluster qstate->transformed which is just P^T*query
		 * minus the global_mean rotation already absorbed by
		 * pt_global_mean). It is rebuilt once per centroid page
		 * scored. Amortising the LUT build across all 32 entries in
		 * a group is the whole reason this is faster than the
		 * per-vector kernel. */
		/* Build the LUT once per query — qstate->transformed is
		 * constant across the whole centroid descent, so we cache
		 * the LUT bytes + lut_delta + lut_bias in PrismCentroidScratch
		 * and reuse them on every subsequent FASTSCAN page. */
		if (!cs->fs_lut_valid)
		{
			vs_fastscan_build_lut_hacc(
					state->qstate->transformed,
					dim,
					cs->fs_lut,
					&cs->fs_lut_delta,
					&cs->fs_lut_bias);
			cs->fs_lut_valid = true;
		}
		float lut_delta = cs->fs_lut_delta;
		float lut_bias	= cs->fs_lut_bias;

		float g_add		 = state->qstate->g_add;
		float sum_t		 = state->qstate->sum_transformed;
		float inv_sqrt_d = state->qstate->inv_sqrt_d;
		float g_error	 = state->qstate->g_error;
		float err_mult	 = state->qstate->error_multiplier;

		char	*content	 = (char *)PageGetContents(page);
		uint32_t entry_count = count;
		uint32_t ngroups	 = (entry_count + VS_FASTSCAN_GROUP - 1) /
						   VS_FASTSCAN_GROUP;

		int32_t accum[VS_FASTSCAN_GROUP];

		for (uint32_t g = 0; g < ngroups; g++)
		{
			uint32_t g_start = g * VS_FASTSCAN_GROUP;
			uint32_t g_count = entry_count - g_start;
			if (g_count > VS_FASTSCAN_GROUP)
				g_count = VS_FASTSCAN_GROUP;

			const BlockNumber *child = (const BlockNumber *)
					prism_centroid_fastscan_group_child(content, g, dim);
			const float *f_add_arr =
					prism_centroid_fastscan_group_f_add(content, g, dim);
			const float *f_rescale_arr =
					prism_centroid_fastscan_group_f_rescale(content, g, dim);
			const float *f_error_arr =
					prism_centroid_fastscan_group_f_error(content, g, dim);
			const uint8_t *codes =
					prism_centroid_fastscan_group_codes(content, g, dim);

			vs_fastscan_accumulate_hacc(codes, cs->fs_lut, accum, dim);

			for (uint32_t v = 0; v < g_count; v++)
			{
				/* De-quantise the LUT accumulator the same way the
				 * posting fastscan path does (see prune_group_neon
				 * in posting_scan.c). */
				float binary_ip = (float)accum[v] * lut_delta + lut_bias;
				float final_dot = (2.0f * binary_ip - sum_t) * inv_sqrt_d;

				Distance est = f_add_arr[v] + g_add -
							   2.0f * f_rescale_arr[v] * final_dot;
				/* Matches rabitq_lower_bound(): err_margin =
				 * multiplier * f_error * g_error, plus a small
				 * floating-point margin proportional to |est|.
				 * error_scale = 0 (the default) zeroes the margin, so
				 * skip the arithmetic in that case. */
				Distance err = 0.0f;
				if (state->error_scale != 0.0f)
					err = state->error_scale *
						  (err_mult * f_error_arr[v] * g_error +
						   1e-5f * fabsf(est));

				offer_candidate(
						topk, page_blkno, g_start + v, child[v], est, err);
			}
		}
		break;
	}
	case PRISM_CENTROID_FMT_HALF:
	{
		float norm_q = (state->metric == DISTANCE_COSINE)
							 ? vs_l2_norm_squared(state->query, dim)
							 : 0.0f;

		for (uint16_t i = 0; i < count; i++)
		{
			const half *hvec = prism_centroid_half_data(page, i, dim);
			Distance	dist;

			switch (state->metric)
			{
			case DISTANCE_INNER_PRODUCT:
				dist = -vs_f16_dot_product(hvec, state->query, dim);
				break;
			case DISTANCE_COSINE:
			{
				float dot	 = vs_f16_dot_product(hvec, state->query, dim);
				float norm_v = vs_f16_norm_sq(hvec, dim);
				float denom	 = sqrtf(norm_q * norm_v);
				dist		 = (denom > 0.0f) ? 1.0f - dot / denom : 1.0f;
				break;
			}
			default: /* L2 */
				dist = vs_f16_l2_squared(hvec, state->query, dim);
				break;
			}

			cs->distances[i] = dist;
		}
		offer_page_candidates(
				topk, page, page_blkno, fmt, dim, count, cs->distances);
		break;
	}
	}

	return count;
}

/*
 * Move the level's top-K into the winners array, nearest first.
 *
 * With overlapping error intervals the top-K holds more than k entries.
 * Returns the number of winners.
 */
static uint32_t
collect_winners(PrismCentroidScratch *scratch)
{
	VsTopK *topk = &scratch->level_topk;

	if (topk->cand_count == 0)
		return 0;

	/* Grow in the scratch's owning context: this runs under whatever
	 * context the route was issued from, which an index build resets
	 * after every tuple. */
	if (topk->cand_count > scratch->entries_cap)
	{
		uint32_t new_cap = scratch->entries_cap * 2;
		while (new_cap < topk->cand_count)
			new_cap *= 2;
		vs_free(scratch->entries_buf);
		scratch->entries_buf = vs_memctx_alloc(
				scratch->memctx, new_cap * sizeof(VsTopKEntry));
		scratch->entries_cap = new_cap;
	}

	uint32_t nresults;
	vs_topk_extract_sorted_unique(topk, scratch->entries_buf, &nresults);
	reserve_winners(scratch, nresults);

	for (uint32_t i = 0; i < nresults; i++)
	{
		const VsTopKEntry *entry  = &scratch->entries_buf[i];
		Candidate		  *winner = &scratch->winners[i];

		winner->child_blkno = entry->payload;
		ItemPointerSet(
				&winner->origin,
				(BlockNumber)(entry->id >> 16),
				(OffsetNumber)(entry->id & 0xFFFF));
		winner->distance = entry->distance;
		winner->error	 = entry->error;
	}

	return nresults;
}

/*
 * Emit all of a centroid page's children as candidates without scoring.
 *
 * Used when a level's selection cannot reject anything (keep >= entry
 * count): the distances would exist only to rank candidates for a
 * selection that keeps them all, and the next level re-scores its own
 * children from scratch, so computing them is pure waste. Candidates
 * are emitted with zero distance/error.
 */
static uint32_t
emit_page_children(
		Page page, BlockNumber page_blkno, Dimension dim, Candidate *cands)
{
	PrismCentroidPageOpaque *opaque		= PRISM_CENTROID_OPAQUE(page);
	uint16_t				 count		= opaque->entry_count;
	PrismCentroidFormat		 fmt		= prism_centroid_page_format(page);
	uint32_t				 cand_count = 0;

	if (fmt == PRISM_CENTROID_FMT_FASTSCAN)
	{
		char	*content = (char *)PageGetContents(page);
		uint32_t ngroups = (count + VS_FASTSCAN_GROUP - 1) / VS_FASTSCAN_GROUP;

		for (uint32_t g = 0; g < ngroups; g++)
		{
			uint32_t g_start = g * VS_FASTSCAN_GROUP;
			uint32_t g_count = count - g_start;
			if (g_count > VS_FASTSCAN_GROUP)
				g_count = VS_FASTSCAN_GROUP;

			const BlockNumber *child = (const BlockNumber *)
					prism_centroid_fastscan_group_child(content, g, dim);

			for (uint32_t v = 0; v < g_count; v++)
			{
				cands[cand_count].child_blkno = child[v];
				ItemPointerSet(
						&cands[cand_count].origin, page_blkno, g_start + v);
				cands[cand_count].distance = 0.0f;
				cands[cand_count].error	   = 0.0f;
				cand_count++;
			}
		}
		return cand_count;
	}

	for (uint16_t i = 0; i < count; i++)
	{
		const PrismCentroidEntryMeta *meta = prism_centroid_meta(page, i);

		cands[cand_count].child_blkno = meta->child_blkno;
		ItemPointerSet(&cands[cand_count].origin, page_blkno, i);
		cands[cand_count].distance = 0.0f;
		cands[cand_count].error	   = 0.0f;
		cand_count++;
	}
	return cand_count;
}

uint32_t
prism_centroid_beam_search(
		const PrismCentroidSearchState *state,
		BlockNumber						first_centroid_blkno,
		uint8_t							nlevels,
		PrismCentroidResult			   *results,
		float						   *centroid_vecs,
		PrismCentroidSearchStats	   *stats)
{
	if (state == NULL || results == NULL || nlevels == 0 ||
		first_centroid_blkno == InvalidBlockNumber)
		return 0;

	Dimension dim		 = state->dim;
	uint32_t  beam_width = state->beam_width;
	uint32_t  nprobe	 = state->nprobe;

	/* Caller-owned scratch: pre-allocated buffers for candidate
	 * arrays and per-page batch scoring. Avoids 8 palloc + 2 memctx
	 * creations per query — a meaningful chunk of the allocator
	 * traffic on the hot path.
	 *
	 * If state->scratch is NULL we fall back to a one-shot
	 * allocation. The fallback exists for tests and ad-hoc callers;
	 * production query paths (PrismQueryState / PrismQueryCtx)
	 * pre-allocate and pass it in. */
	PrismCentroidScratch *scratch		= state->scratch;
	PrismCentroidScratch *owned_scratch = NULL;
	if (scratch == NULL)
	{
		owned_scratch = prism_centroid_scratch_create(dim, beam_width);
		if (owned_scratch == NULL)
			return 0;
		scratch = owned_scratch;
	}

	/* Invalidate the per-query fastscan LUT cache. Built lazily on
	 * first FASTSCAN page encountered, then reused for all subsequent
	 * pages in this query. */
	scratch->fs_lut_valid = false;

	/* centroid_vecs: will be used later for copying centroid vectors */
	(void)centroid_vecs;

	/* Each level scores its pages into the scratch's top-K, then moves
	 * the survivors into the winners array for the next level to expand. */

	uint32_t centroid_pages_read = 0;

	/* beam_width is the intermediate-level keep; the leaf level always
	 * returns nprobe (see keep below), and beam_width*fan_out >= nprobe
	 * covers the top-nprobe leaves, so beam_width may be < nprobe. */
	if (beam_width < 1)
		beam_width = 1;

	uint32_t level0_keep = (nlevels == 1) ? nprobe : beam_width;

	/* Level 0: read root centroid page(s), score ALL centroids.
	 *
	 * Fast path: when the root is a single page whose entry count does
	 * not exceed the level-0 keep, selection cannot reject anything —
	 * scoring would rank candidates for a no-op selection, and level 1
	 * re-scores its own children anyway. Emit the children directly
	 * and skip both the scoring and the top-K pass. */
	uint32_t	cand_count	= 0;
	uint32_t	scored		= 0;
	bool		level0_full = false;
	BlockNumber blkno		= first_centroid_blkno;

	vs_topk_reset_to_k(&scratch->level_topk, level0_keep);

	while (blkno != InvalidBlockNumber)
	{
		Page page = vs_storage_read_page(state->storage, blkno);
		PrismCentroidPageOpaque *opaque = PRISM_CENTROID_OPAQUE(page);
		centroid_pages_read++;

		if (scored == 0 && opaque->next_blkno == InvalidBlockNumber &&
			opaque->entry_count <= level0_keep && nlevels > 1)
		{
			reserve_winners(scratch, opaque->entry_count);
			cand_count =
					emit_page_children(page, blkno, dim, scratch->winners);
			level0_full = true;
		}
		else
			scored += score_page(state, page, blkno, dim, scratch);

		BlockNumber next_blkno = opaque->next_blkno;
		vs_storage_release_page(state->storage, blkno);
		blkno = next_blkno;
	}
	if (stats)
		stats->dist_calcs += scored;

	/* The top-K keeps the level's k candidates with the smallest upper
	 * bounds, plus any whose lower bound overlaps the threshold. For exact
	 * formats (error = 0) that is exactly k. */
	if (!level0_full)
		cand_count = collect_winners(scratch);

	/* Intermediate levels: expand winners via child_blkno */
	for (uint8_t level = 1; level < nlevels; level++)
	{
		uint32_t keep = (level == nlevels - 1) ? nprobe : beam_width;

		scored = 0;
		vs_topk_reset_to_k(&scratch->level_topk, keep);

		for (uint32_t i = 0; i < cand_count; i++)
		{
			BlockNumber cb = scratch->winners[i].child_blkno;

			while (cb != InvalidBlockNumber)
			{
				Page page = vs_storage_read_page(state->storage, cb);
				centroid_pages_read++;
				scored += score_page(state, page, cb, dim, scratch);
				PrismCentroidPageOpaque *opaque = PRISM_CENTROID_OPAQUE(page);
				BlockNumber				 nb		= opaque->next_blkno;
				vs_storage_release_page(state->storage, cb);
				cb = nb;
			}
		}
		if (stats)
			stats->dist_calcs += scored;

		cand_count = collect_winners(scratch);
	}

	const Candidate *live = scratch->winners;

	/* Build results in caller-owned memory (cap at nprobe) */
	uint32_t result_count = cand_count < nprobe ? cand_count : nprobe;
	for (uint32_t i = 0; i < result_count; i++)
	{
		results[i].posting_head = live[i].child_blkno;
		results[i].distance		= live[i].distance;
		results[i].error		= live[i].error;
	}

	/* Extract centroid vectors for winning clusters.
	 * Only meaningful for FLOAT/HALF centroid pages — RaBitQ is a
	 * lossy binary encoding, so the full-precision centroid cannot
	 * be recovered. RaBitQ callers must obtain pt_centroid from its
	 * dedicated location (e.g., the first posting page). Skip the
	 * loop entirely rather than re-reading pages for nothing. */
	if (centroid_vecs != NULL && result_count > 0 && state->qstate == NULL)
	{
		BlockNumber prev_blk  = InvalidBlockNumber;
		Page		prev_page = NULL;

		for (uint32_t i = 0; i < result_count; i++)
		{
			BlockNumber	 blk = ItemPointerGetBlockNumber(&live[i].origin);
			OffsetNumber idx = ItemPointerGetOffsetNumber(&live[i].origin);

			Page page;
			if (blk == prev_blk)
			{
				page = prev_page;
			}
			else
			{
				if (prev_page != NULL)
					vs_storage_release_page(state->storage, prev_blk);
				page = vs_storage_read_page(state->storage, blk);
				centroid_pages_read++;
				prev_blk  = blk;
				prev_page = page;
			}

			float			   *dst = centroid_vecs + (size_t)i * dim;
			PrismCentroidFormat fmt = prism_centroid_page_format(page);

			switch (fmt)
			{
			case PRISM_CENTROID_FMT_FLOAT:
			{
				const float *src = prism_centroid_float_data(page, idx, dim);
				memcpy(dst, src, dim * sizeof(float));
				break;
			}
			case PRISM_CENTROID_FMT_HALF:
			{
				const half *src = prism_centroid_half_data(page, idx, dim);
				for (Dimension d = 0; d < dim; d++)
					dst[d] = vs_half_to_float(src[d]);
				break;
			}
			case PRISM_CENTROID_FMT_RABITQ:
			case PRISM_CENTROID_FMT_FASTSCAN:
				/* Unreachable — both are lossy binary encodings and
				 * the outer guard skips this branch when the page
				 * format isn't FLOAT/HALF. */
				break;
			}
		}

		if (prev_page != NULL)
			vs_storage_release_page(state->storage, prev_blk);
	}

	if (stats)
		stats->pages_read = centroid_pages_read;

	if (owned_scratch != NULL)
		prism_centroid_scratch_free(owned_scratch);

	return result_count;
}
