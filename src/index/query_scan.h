/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * query_scan.h - Shared query execution for ANN search
 *
 * PrismQueryState owns all pre-allocated buffers for query execution.
 * Shared between standalone and PG. The per-query execute path
 * does zero allocations (except rare topk candidate buffer growth).
 *
 * Usage:
 *   PrismQueryState qs;
 *   prism_query_state_init(&qs, &index_base, max_k, max_nprobe);
 *
 *   PrismQueryRow row;
 *   prism_query_begin(&qs, query, k, nprobe, mode, true, false, &stats);
 *   while (prism_query_next(&qs, &row))
 *       ...
 *   prism_query_end(&qs);
 *
 *   prism_query_state_cleanup(&qs);
 */

#ifndef PRISM_QUERY_SCAN_H
#define PRISM_QUERY_SCAN_H

#include "algo/topk.h"
#include "index/candidate_store.h"
#include "index/centroid_search.h"
#include "index/index_base.h"
#include "index/posting_scan.h"

/* ----------------------------------------------------------------
 * Query statistics
 * ---------------------------------------------------------------- */

typedef struct PrismQueryStats
{
	uint32_t centroid_pages_read;
	uint32_t posting_pages_read;
	uint32_t posting_pages_skipped; /* tombstoned all-dead pages skipped */
	uint32_t posting_entries_scanned;
	uint32_t clusters_scanned;
	/* Adaptive probing was on, and it ended the scan before nprobe lists. */
	bool adaptive_probing;
	bool stopped_early;
	/* Per-phase wall time in nanoseconds (0 when not measured). */
	uint64_t centroid_ns; /* query rotation + centroid beam search */
	uint64_t posting_ns;  /* cluster scan */
	uint64_t rerank_ns;	  /* first rerank: selection and heap fetches */
	uint64_t rotation_ns; /* query rotation P^T*query (part of centroid_ns) */
	/* Routing-quality diagnostic: deepest probe rank (0-based) among the
	 * final top-k results, i.e. how many probed clusters were needed. */
	uint32_t max_contrib_rank;
} PrismQueryStats;

/*
 * Scored rows a scan is expected to hold for each row of its top-k.
 *
 * The error bounds let through more rows than the top-k returns, and the
 * scan holds all of them until it has reranked them. This is an estimate
 * for pricing, and a query can hold more. The scan's work_mem budget
 * prices a row of top-k from it (see PRISM_TOP_K_BYTES_PER_ROW in
 * src/pg/scan.c).
 */
#define PRISM_QUERY_CAND_PER_K 16

/* ----------------------------------------------------------------
 * Query state — pre-allocated, reused across queries
 * ---------------------------------------------------------------- */

/* One row of a query's result. */
typedef struct PrismQueryRow
{
	/* Heap TID. Standalone packs the vector id into it. */
	ItemPointerData tid;
	Distance		distance;
} PrismQueryRow;

typedef struct PrismQueryState
{
	/*
	 * Owns every buffer below, so that discarding the state is one delete
	 * and cannot miss an allocation. The top-k's and the centroid
	 * scratch's own contexts are created under it and go with it.
	 *
	 * Buffers here are sized to max_k and max_nprobe (the few that grow,
	 * grow within those bounds): resizing means building a new state, and
	 * the old one has to go somewhere. The
	 * posting scan's pinned page is the one thing a context teardown
	 * cannot release, which is why prism_query_state_cleanup exists rather
	 * than callers deleting this directly.
	 */
	VsMemCtx memctx;

	PrismIndexBase *index;
	uint32_t		max_k;
	uint32_t		max_nprobe;

	/* The query is NULL or has no direction under cosine, so every distance
	 * is NaN. */
	bool query_undefined;

	/* Pre-allocated query buffers */
	float	*query_buf;
	float	*pt_query;
	float	*beam_transformed;
	float	*cluster_transformed;
	uint8_t *beam_query_bits;
	uint8_t *cluster_query_bits;

	RaBitQQueryState beam_qs;
	RaBitQQueryState cluster_qs;

	/* Pre-allocated search state (reset per query) */
	PrismCentroidResult	 *beam_results;
	PrismCentroidScratch *centroid_scratch;
	VsTopK				  topk;
	PrismPostingScan	  pscan;

	/* Scored rows the query has not reranked */
	PrismCandidateStore *store;

	/* Probe-order scratch: exact centroid distance + index per routed
	 * cluster, used to re-rank the expanded probe set (prism.probe_expand).
	 * Sized to max_nprobe at init. */
	float	 *probe_dists;
	uint32_t *probe_order;
	/* Where each routed cluster's chain continues after its head, noted by
	 * the re-rank for the scan to read ahead. Sized to max_nprobe. */
	BlockNumber *probe_next;
	/* Spilled layout only: the references the probe re-rank gathered, kept
	 * for the scan pass so a reference chain is read once per query, and
	 * the block each list's entries begin on. Sized to the routed set the
	 * first time it is expanded and grown when a later query routes more
	 * (bounded by max_nprobe and probe_refs_max); NULL for an inline
	 * layout, which reads the reference off the pinned head. A routed
	 * cluster past probe_refs_cap keeps no reference, so the scan pass
	 * reads its chain again. */
	float		*probe_refs;
	BlockNumber *probe_entries;
	uint32_t	 probe_refs_cap; /* clusters the two buffers hold */
	uint32_t	 probe_refs_max; /* most they may hold, a byte budget */

	/*
	 * Reranked rows the query has not returned. A rerank adds to them and
	 * a batch takes the nearest. They are in no order while the query is
	 * on its first batch, which most queries never leave, and a min-heap
	 * on exact distance once it carries on.
	 */
	VsTopKEntry *reranked;
	uint32_t	 nreranked;
	uint32_t	 reranked_cap;
	bool		 reranked_is_heap;

	/*
	 * The batch, which is the rows the query returns next, nearest first.
	 * A batch is k rows, or fewer when the query is about to end, or more
	 * when keep_ties extends it through a tied run.
	 */
	VsTopKEntry *batch;
	uint32_t	 batch_len;
	uint32_t	 batch_cap;
	uint32_t	 batch_next; /* the row prism_query_next returns next */
	/* Rows in the first batch */
	uint32_t nresults;

	/* Rerank candidates the first batch may draw from. 0 is no limit. */
	uint32_t pool;
	/* Fewest rows a later rerank takes from the store at once. 0 when
	 * the pool was set by the user, which bounds every rerank. */
	uint32_t refill_rows;

	/* Rows given to the rerank so far, and the time spent on them */
	uint64_t rows_reranked;
	uint64_t rerank_ns;

	/* What a later rerank needs to know of the query in progress */
	const float *query; /* the state's own copy */
	uint32_t	 k;
	uint32_t	 nprobe;
	bool		 rerank;
	bool		 keep_ties;
} PrismQueryState;

/* ----------------------------------------------------------------
 * API
 * ---------------------------------------------------------------- */

void prism_query_state_init(
		PrismQueryState *qs,
		PrismIndexBase	*index,
		uint32_t		 max_k,
		uint32_t		 max_nprobe);

void prism_query_state_cleanup(PrismQueryState *qs);

/*
 * Start one ANN search query. The rows come from prism_query_next.
 *
 * Normalizes the query (cosine), runs beam search over centroids,
 * scans posting lists, and collects approximate candidates.
 *
 * The query may be NULL when the caller has none, such as a NULL ORDER BY
 * argument. No row has a distance to it, and none to a zero vector under
 * cosine. Any rows answer such a query, each at a NaN distance.
 *
 * keep_ties returns the whole run of rows sharing the k-th exact
 * distance rather than cutting it at k, for a caller that breaks ties
 * on something the index cannot see (ORDER BY distance, id). It needs
 * exact distances, so it does nothing without rerank.
 *
 * The state keeps its own copy of the query.
 */
void prism_query_begin(
		PrismQueryState *qs,
		const float		*query,
		uint32_t		 k,
		uint32_t		 nprobe,
		VsDistanceMode	 mode,
		bool			 rerank,
		bool			 keep_ties,
		PrismQueryStats *stats);

/*
 * Fetch the next row of the query. Returns false when there are no more.
 *
 * Rows come in batches of k. The first batch is the query's top-k,
 * nearest first. When it is used up the query carries on with the rows it
 * scored but has not returned, and makes a new batch from the nearest of
 * them each time, until those rows run out.
 *
 * The order is relaxed past the first batch, and that is intended. Each
 * batch is sorted, but a row in a later batch can be nearer than a row
 * returned before it, because the rows it is chosen from were ranked by
 * approximate distance. A caller that needs one exact order over all the
 * rows has to sort them itself.
 */
bool prism_query_next(PrismQueryState *qs, PrismQueryRow *row);

/* Finish the query. The state can then begin another. */
void prism_query_end(PrismQueryState *qs);

/*
 * Run a query and return its first k rows as an array, for a caller that
 * wants no more than those. Returns the number of rows, which are
 * qs->batch[i], each with its id and distance.
 */
uint32_t prism_query_execute(
		PrismQueryState *qs,
		const float		*query,
		uint32_t		 k,
		uint32_t		 nprobe,
		VsDistanceMode	 mode,
		bool			 rerank,
		bool			 keep_ties,
		PrismQueryStats *stats);

/* Cap the exact-rerank candidate pool: 0 = automatic (3 * k *
 * nprobe^0.15, growing further under noisy estimates), -1 = unlimited,
 * positive = absolute cap (never effective below k). */
void prism_query_set_rerank_pool(int32_t n);

/*
 * Size of the rerank pool -- how many candidates the scan will score
 * exactly -- for a given k and nprobe, without the scan's own noise-driven
 * floor.
 *
 * Returns 0 when the pool is uncapped, which means every threshold survivor
 * is reranked rather than none of them. Shared with the cost model.
 */
uint32_t prism_query_rerank_pool_estimate(uint32_t k, uint32_t nprobe);

/*
 * Leaf clusters the centroid beam routes to in order to read nprobe of
 * them, capped at cap. More than nprobe for compressed centroid formats,
 * which route wide and let phase A re-rank on exact distances; exactly
 * nprobe for the exact formats. Called by prism_query_execute and the cost
 * model.
 */
uint32_t prism_query_routed_clusters(
		uint32_t nprobe, uint32_t cap, PrismCentroidFormat centroid_format);

/*
 * Centroid slots the beam keeps per intermediate level for a given nprobe.
 * A fraction of nprobe raised by three floors below which leaves become
 * unreachable outright. Called by prism_query_execute and the cost model.
 */
uint32_t prism_query_beam_width(
		uint32_t nprobe, uint32_t nlist, uint32_t fan_out, double beam_scale);

/*
 * Probe-order refinement (prism.probe_expand).
 *
 * Routes ceil(nprobe * expand) leaf candidates through the centroid
 * beam, re-ranks them by EXACT query-centroid distance (the
 * full-precision rotated centroid on each cluster's first posting
 * page), and scans only the best nprobe in that order — fixing the
 * probe-order noise of compressed (RaBitQ) centroid routing.
 *
 * 1.0 means no expansion (identity). Enabled by default (2.0): gains
 * saturate around a factor of 2. The extra routed candidates are
 * capped (PRISM_PROBE_EXPAND_MAX_EXTRA) so overhead stays bounded at
 * large nprobe, and the phase is skipped for indexes whose centroid
 * pages are exact (float/half) — there is no ordering noise to fix.
 */
void prism_query_set_probe_expand(double expand);

/*
 * Adaptive probing (prism.adaptive_probing).
 *
 * Lists are scanned closest first, so the ones that improve the top-k come
 * early and the rest add nothing. With adaptive probing on, a scan stops
 * once more lists have passed without improving the top-k than patience
 * times the rank of the last list that did. nprobe is then the most lists
 * a query scans rather than the number it scans.
 *
 * A scan never stops before the top-k is full, and always lets a minimum
 * number of lists pass first (see PRISM_ADAPTIVE_MIN_LISTS).
 *
 * Off by default. Patience (prism.adaptive_probing_patience) defaults to 8;
 * higher values scan further for a little more recall, lower ones stop
 * sooner.
 */
void prism_query_set_adaptive_probing(bool enabled);
void prism_query_set_adaptive_probing_patience(double patience);

/*
 * Route a vector to its nearest leaf posting list(s) — the centroid-search
 * half of prism_query_execute, without scanning postings. Normalizes the
 * vector (cosine), rotates it into qs->pt_query, and runs the beam search.
 * Returns the number of leaves found; qs->beam_results[0..return) hold them
 * (posting_head), and qs->pt_query holds P^T * (normalized vector) for the
 * caller to reuse (the insert path encodes from it). beam_stats may be NULL.
 *
 * Shared so an inserted vector routes exactly the way a query does.
 */
uint32_t prism_query_route(
		PrismQueryState			 *qs,
		const float				 *query,
		uint32_t				  nprobe,
		VsDistanceMode			  mode,
		PrismCentroidSearchStats *beam_stats);

/*
 * Default nprobe for an index with `nlist` clusters, used when the
 * caller does not set one. Recall at a fixed nprobe/nlist ratio rises
 * with cluster count, so iso-recall nprobe grows roughly with
 * sqrt(nlist): 0.5 * sqrt(nlist) measured ~0.93-0.96 recall@10 across
 * the 10M-100M benchmark sweeps. Floored at 10 so tiny indexes probe
 * a meaningful set, capped at 2048 (past the measured range; explicit
 * settings go higher), and never above nlist itself.
 */
uint32_t prism_auto_nprobe(uint32_t nlist);

/*
 * Floor for the centroid-search beam width, in tree candidates. The
 * benchmark-tuned query shapes keep the beam equal to nprobe at small
 * nprobe (wide routing matters most when few lists are probed) and at
 * half of nprobe beyond it; with centroid_beam_scale at its 0.5
 * default, flooring the beam at this many candidates — never more
 * than nprobe — reproduces exactly that two-regime shape.
 */
#define PRISM_CENTROID_BEAM_FLOOR 80

#endif /* PRISM_QUERY_SCAN_H */
