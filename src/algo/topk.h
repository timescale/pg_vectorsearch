/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * topk.h - Bounded top-K collection for nearest neighbor results
 *
 * Collects candidates that could be in the true top-K based on
 * RaBitQ error bounds. Two internal structures work together:
 *
 *   1. Threshold heap: max-heap of K upper bounds (distance + error).
 *      Tracks the Kth-smallest upper bound seen so far. A candidate
 *      is pruned when its lower bound >= this threshold (there are
 *      already K candidates that are definitely closer).
 *
 *   2. Candidate buffer: growable array of all entries that passed
 *      the threshold check. May contain more than K entries because
 *      error intervals can overlap near the Kth position.
 *
 * After the scan, the buffer contains the full rerank set. The
 * caller fetches full-precision vectors for overlapping candidates,
 * reranks, and takes the true top-K.
 *
 * Usage:
 *   VsTopK topk;
 *   vs_topk_init(&topk, k);
 *
 *   vs_topk_insert(&topk, distance, error, id);
 *   // ... more inserts ...
 *
 *   VsTopKEntry *results = vs_alloc(topk.cand_count * sizeof(...));
 *   uint32_t count;
 *   vs_topk_extract_sorted(&topk, results, &count);
 *   vs_topk_cleanup(&topk);
 */

#ifndef VS_TOPK_H
#define VS_TOPK_H

#include <math.h>
#include <stdint.h>

#include "core/memory.h"
#include "core/types.h"

/* ----------------------------------------------------------------
 * Top-K entry
 * ---------------------------------------------------------------- */
typedef struct VsTopKEntry
{
	Distance distance; /* estimated distance */
	Distance error;	   /* symmetric error margin (>= 0) */
	uint64_t id;	   /* encoded TID or generic identifier */
	uint32_t src;	   /* diagnostic: source rank stamped at insert */
	uint32_t payload;  /* caller's data, carried with the entry */
} VsTopKEntry;

/* ----------------------------------------------------------------
 * Top-K collection
 *
 * Binary max-heap array for threshold tracking, in both the standalone
 * and PG builds.
 * ---------------------------------------------------------------- */
typedef struct VsTopK
{
	Distance	*ub_heap;		/* binary max-heap of K upper bounds */
	uint64_t	*ub_ids;		/* parallel array: ID for each heap entry */
	uint32_t	 ub_count;		/* entries in threshold heap (<= k) */
	uint32_t	 k;				/* target K */
	uint32_t	 k_capacity;	/* allocated ub_heap/ub_ids capacity */
	VsTopKEntry *candidates;	/* growable candidate buffer */
	uint32_t	 cand_count;	/* buffered candidates */
	uint32_t	 cand_capacity; /* allocated capacity */
	uint32_t	 cur_src;		/* diagnostic: rank stamped onto inserts */
	/* Entries the threshold heap has taken in, appended or in place of a
	 * worse one. Only differences mean anything: it wraps and is never
	 * reset. */
	uint32_t ub_admitted;
	/*
	 * Admit a candidate whose lower bound is level with the threshold,
	 * instead of only one strictly below it. Such a candidate can never
	 * beat the k-th, only tie it, so this matters just where the caller
	 * breaks ties on something this collection cannot see. Off by
	 * default: retaining a run nothing can use costs memory for nothing.
	 *
	 * Set it before the first insert; eff_threshold is derived from it.
	 *
	 * Limitation: the run it retains is not bounded. The candidate
	 * buffer grows with however many rows tie, and work_mem does not
	 * cover it -- work_mem sizes k, and the rerank pool caps what is
	 * reranked, neither of which limits what is buffered during the
	 * scan. A query over a large run of duplicate vectors can therefore
	 * hold far more than its settings suggest. Leaving it off, which is
	 * every query without a tie-breaker, keeps the old behaviour and
	 * the old memory profile exactly.
	 */
	bool keep_ties;
	/*
	 * vs_topk_threshold's value, maintained on every change to the heap
	 * root or to ub_count rather than recomputed per read. Keeping the
	 * mode out of the comparison is what makes it free: the read is one
	 * load, and the hot insert path is identical whichever mode is set.
	 */
	Distance eff_threshold;
	VsMemCtx memctx; /* owning context for all allocations */

	/* Id -> heap position map for vs_topk_insert's dedup lookup, built
	 * on the first deduping insert. */
	uint64_t *map_ids;	 /* open-addressing keys */
	uint32_t *map_pos;	 /* heap position per slot, UINT32_MAX if free */
	uint32_t *ub_slot;	 /* map slot per heap position */
	uint32_t  map_mask;	 /* map slots - 1 */
	uint32_t  map_shift; /* 64 - log2(map slots) */

	/* Slots of the id set an extract removes duplicates with, kept from
	 * one extract to the next. */
	uint64_t *dedup_slots;
	uint32_t  dedup_nslots;
} VsTopK;

/* ----------------------------------------------------------------
 * API
 * ---------------------------------------------------------------- */

/*
 * Initialize a top-K collection. Creates a child memory context
 * under the current context for internal buffers. Caller must be
 * in a context with the desired lifetime.
 * Use vs_topk_cleanup() to free.
 */
void vs_topk_init(VsTopK *topk, uint32_t k);

/* Free internal buffers (does not free the VsTopK struct itself). */
void vs_topk_cleanup(VsTopK *topk);

/*
 * Create a heap-allocated top-K collection.
 * Returns NULL on allocation failure.
 */
VsTopK *vs_topk_create(uint32_t k);

/* Free a heap-allocated top-K collection. */
void vs_topk_destroy(VsTopK *topk);

/* Reset to empty state (reuses existing storage). */
void vs_topk_reset(VsTopK *topk);

/*
 * Reset to empty state AND change k. Reuses the existing memory
 * context (preserves the per-topk arena) but re-allocates ub_heap /
 * ub_ids / candidates within it. Cheap compared to a full init +
 * cleanup pair, because the memctx itself isn't created or destroyed.
 *
 * Use this when the same VsTopK is reused across calls that may
 * want different k values (e.g. beam-search keeps beam_width
 * candidates at intermediate levels, nprobe at the last).
 */
void vs_topk_reset_to_k(VsTopK *topk, uint32_t k);

/*
 * Same as vs_topk_insert but skips the per-insert dedup lookup.
 * Use ONLY when the caller guarantees all ids are unique. The cluster
 * scan (where SOAR / boundary replicas can collide) must keep using
 * vs_topk_insert; centroid beam search and similar code that
 * inserts each candidate exactly once should use this fast path.
 * It keeps a dedup map that vs_topk_insert built up to date, so the
 * two can be mixed on one top-K.
 */
void vs_topk_insert_unique(
		VsTopK *topk, Distance distance, Distance error, uint64_t id);

/* As vs_topk_insert_unique, carrying `payload` on the entry. */
void vs_topk_insert_unique_payload(
		VsTopK	*topk,
		Distance distance,
		Distance error,
		uint64_t id,
		uint32_t payload);

/*
 * Insert a candidate. Pruned if lower_bound >= threshold.
 * Otherwise updates the threshold heap and appends to the
 * candidate buffer.
 */
void
vs_topk_insert(VsTopK *topk, Distance distance, Distance error, uint64_t id);

/*
 * Current pruning threshold: the Kth-smallest upper bound
 * (distance + error) seen so far. Returns INFINITY if fewer
 * than K upper bounds have been recorded.
 */
static inline Distance
vs_topk_threshold(const VsTopK *topk)
{
	return topk->eff_threshold;
}

/*
 * Extract candidates sorted by distance ascending. Filters out
 * stale entries whose lower bound now exceeds the final threshold.
 *
 * results[] must have space for topk->cand_count entries (upper
 * bound; actual count returned via *count_out may be smaller).
 *
 * Does not reset the collection — call vs_topk_reset() or
 * vs_topk_cleanup() when done with the results.
 */
void vs_topk_extract_sorted_capped(
		VsTopK *topk, VsTopKEntry *results, uint32_t *count_out, uint32_t cap);
void vs_topk_extract_sorted(
		VsTopK *topk, VsTopKEntry *results, uint32_t *count_out);

/*
 * How many of the nearest entries to look at for each distinct id wanted.
 * An id is stored at most twice, once for its own list and once as a
 * SOAR replica, so two per id always hold enough and three leaves margin.
 */
#define VS_TOPK_ENTRIES_PER_ID 3

/*
 * Keep rows whose lower bound is within the final threshold. Return the
 * compacted buffer and set *count_out to its new row count. The caller
 * may reorder the returned rows. They stay valid until the collection is
 * reset or cleaned up, and nothing may be inserted in between.
 */
VsTopKEntry *vs_topk_survivors(VsTopK *topk, uint32_t *count_out);

/*
 * Sort the `want` nearest of entries[0, n) to the front, nearest first and
 * equal distances by id. The others follow in no order. Of the entries
 * tied at the cut, those with the smallest ids make it to the front.
 * Returns how many were sorted, which is n when there are fewer than
 * `want`.
 */
uint32_t
vs_topk_entries_sort_nearest(VsTopKEntry *entries, uint32_t n, uint32_t want);

/*
 * Move the `want` nearest of n entries to the front. Neither part is
 * put in order, and which of the entries tied at the cut make it to
 * the front is not defined.
 */
void vs_topk_entries_select_nearest(
		VsTopKEntry *entries, uint32_t n, uint32_t want);

/*
 * A min-heap of entries on distance, with equal distances ordered by id.
 * Heapify makes one of n entries in any order. Push adds an entry to a
 * heap of n entries, in an array with room for it. Pop removes the
 * nearest entry from a heap of n entries, n > 0.
 */
void vs_topk_entries_heapify(VsTopKEntry *entries, uint32_t n);
void
vs_topk_entries_heap_push(VsTopKEntry *heap, uint32_t n, VsTopKEntry entry);
VsTopKEntry vs_topk_entries_heap_pop(VsTopKEntry *heap, uint32_t n);

/*
 * Rows to return from a distance-sorted result when the caller breaks
 * ties on something this collection cannot see: `keep`, extended
 * through the run of entries sharing the keep-th distance.
 *
 * Cutting that run would hand the caller an arbitrary part of it, and
 * ordering part of a run decides nothing. Returns n when the run
 * reaches the end, or keep when nothing ties.
 */
uint32_t vs_topk_ties_at(const VsTopKEntry *sorted, uint32_t n, uint32_t keep);

/* As above, but skips the duplicate-id pass; ids must be unique. */
void vs_topk_extract_sorted_unique(
		VsTopK *topk, VsTopKEntry *results, uint32_t *count_out);

#endif /* VS_TOPK_H */
