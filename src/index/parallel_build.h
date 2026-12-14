/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * parallel_build.h - Parallel index build (worker + leader shared decls)
 *
 * Phased parallel build, barrier-synchronized:
 *   Sampling: workers cooperatively scan the heap into a bounded,
 *     budget-sized sample region (a dedicated segment, released once
 *     clustering is done).
 *   Clustering: root k-means over the sample (leader reduces between
 *     iterations), then per-root-child subtrees in batched ring slots;
 *     the leader records each batch's layout and spills the subtree
 *     blobs, then streams every centroid + head page to disk by itself.
 *   Refine (when subsampled): workers route the full table page-backed
 *     and accumulate per-leaf means; the leader rewrites the heads.
 *   Posting: workers route + encode into a cluster-keyed shared sort;
 *     the leader merges runs and writes the posting lists.
 */

#ifndef PRISM_PARALLEL_BUILD_H
#define PRISM_PARALLEL_BUILD_H

/*
 * Back-end primitives the parallel build runs on. The standalone shims live in
 * src/standalone/; a PostgreSQL build uses the real PG headers. This guard is
 * the single place that switch is made — the standalone headers carry no PG
 * branch of their own.
 */
#ifdef VS_STANDALONE
#include "standalone/barrier.h"
#include "standalone/pg_compat.h" /* Size, BlockNumber, ItemPointerData, Relation */
#include "standalone/shm_toc.h"
#else
#include <postgres.h>

#include <storage/barrier.h>
#include <storage/block.h>
#include <storage/dsm.h>
#include <storage/itemptr.h>
#include <storage/shm_toc.h>
#include <utils/rel.h>
#endif

#include <inttypes.h>

#include "algo/hkmeans.h"
#include "core/log.h"
#include "core/memory.h"
#include "core/types.h"
#include "index/centroid_page.h" /* PrismCentroidFormat */
#include "index/posting_build.h"
#include "index/storage.h" /* VsStorage */
#include "quant/rabitq.h"

/* Forward decl so prism_build_scan's prototype can reference it without
 * pulling in the executor headers; callers that pass one already have the full
 * type.
 */
struct IndexInfo;

/*
 * Per-vector build scan callback (back-end-neutral): the PG scan adapter
 * unwraps each heap tuple's Datum to the vector's data pointer, and the
 * standalone work-stealing scan points straight into its vector array. The tid
 * is the real heap TID under PG and a reversibly-synthesized one in
 * standalone.
 */
typedef void (*PrismBuildScanCb)(
		void *state, ItemPointerData tid, const float *vec);

/* ----------------------------------------------------------------
 * shm_toc region keys (the toc is a DSM segment in PG, a heap arena in
 * standalone). A few regions are PG-only (WAL/buffer usage, query text) but
 * their keys live here with the rest for one contiguous numbering.
 * ---------------------------------------------------------------- */

#define PRISM_DSM_KEY_SHARED	   UINT64CONST(0xB000000000000001)
#define PRISM_DSM_KEY_WAL_USAGE	   UINT64CONST(0xB000000000000006)
#define PRISM_DSM_KEY_BUFFER_USAGE UINT64CONST(0xB000000000000007)
#define PRISM_DSM_KEY_QUERY_TEXT   UINT64CONST(0xB000000000000008)
#define PRISM_DSM_KEY_BARRIER	   UINT64CONST(0xB000000000000009)
#define PRISM_DSM_KEY_SAMPLES	   UINT64CONST(0xB00000000000000A)
#define PRISM_DSM_KEY_CENTROIDS	   UINT64CONST(0xB00000000000000B)
#define PRISM_DSM_KEY_KM_WORKERS   UINT64CONST(0xB00000000000000C)
#define PRISM_DSM_KEY_ROOT_ASSIGN  UINT64CONST(0xB00000000000000E)
#define PRISM_DSM_KEY_SORTSHARED   UINT64CONST(0xB000000000000012)
/* Page-backed phase-3 routing: the global mean, published by the leader before
 * the tree-ready barrier so workers route exactly as the query/insert paths
 * do. The posting-head base (see prism_leaf_head_blkno) is a scalar in
 * PrismBuildShared, not a shared array. */
#define PRISM_DSM_KEY_GLOBAL_MEAN UINT64CONST(0xB000000000000014)

/* ----------------------------------------------------------------
 * PrismBuildShared — back-end-neutral shared build state
 *
 * Immutable config set by the leader before the workers start, plus counters
 * the workers update concurrently during the posting scan under a lock the
 * back-end owns (prism_pbuild_worker_add_counts). Each back-end embeds this as
 * the first member of its own struct carrying the back-end-specific state —
 * for PG, the relation OIDs, query id, the spinlock, and a trailing
 * ParallelTableScanDesc (see PrismBuildSharedPg in parallel_backend.c).
 * ---------------------------------------------------------------- */

typedef struct PrismBuildShared
{
	/* Immutable — set by the leader before launch */
	Dimension	   dim;
	DistanceMetric metric;
	uint32_t	   nlist;
	uint32_t	   fan_out;
	double		   soar_lambda;
	double		   boundary_epsilon;
	bool		   fastscan;
	PrismPostingReferenceFormat
						ref_format; /* posting-list reference element type */
	PrismCentroidFormat centroid_format;
	uint64_t			rabitq_seed;
	/* Planned as 1 + planned workers (it sizes the per-participant DSM
	 * regions), then narrowed by prism_pbuild_launch to 1 + the workers that
	 * actually started when the launch falls short. Work partitioned by
	 * participant must use this count; region sizing keeps the planned
	 * value and leaves the tail slots unused. */
	int nparticipants;
	/* CREATE INDEX CONCURRENTLY: the leader scans with an MVCC snapshot and
	 * participants take weak relation locks. Workers must mark their rebuilt
	 * IndexInfo concurrent too, or heapam's snapshot/OldestXmin check trips.
	 */
	bool concurrent;
	/* Posting sort work budget (KB); PG sets it from maintenance_work_mem,
	 * standalone leaves it 0 (its in-memory sorter ignores it). The shared
	 * phase-3 code reads this instead of the PG-only GUC. */
	int work_mem_kb;

	/* K-means config */
	uint32_t max_samples_per_worker;
	uint32_t km_max_iterations;
	float	 km_tolerance;
	uint32_t km_k; /* root k-means k (= fan_out) */

	/* Refine gate input, set at setup: the sample-per-leaf threshold below
	 * which a subsampled build refines the leaf encode references on the
	 * full table (0 = refinement off; standalone leaves it 0). Whether the
	 * build IS subsampled is decided empirically from the sampling pass:
	 * each participant counts the live rows its scan saw next to the rows
	 * it kept, and kept < seen means the sample excludes real rows. */
	uint32_t refine_threshold;

	/* The refine decision. The LEADER makes it after clustering -- the
	 * actual leaf count is only known then, and dividing the collected
	 * samples by the worst-case leaf bound would understate samples-per-leaf
	 * and refine too eagerly -- and publishes it before the tree-ready
	 * barrier. Workers read it after that barrier, so leader and workers
	 * gate the refine phase (and its barriers) identically. */
	bool refine;

	/* Tile capacity (leaves) of the refine accumulator that overlays the
	 * sample region once sampling is done; sized at setup
	 * (the back-end bounds it by its memory budget AND the sample region's
	 * size, since the overlay lives inside that region). */
	uint32_t refine_tile_cap;

	/* Counters — updated concurrently under the back-end's lock */
	double reltuples;
	double indtuples;
	double soar_dupes;

	/* K-means convergence — set by leader between barriers */
	bool km_converged;

	/* Per-child subtree blob slot size (bytes) in the child-subtrees region;
	 * set by the leader before launch so workers can index their slot. */
	/* Written by the leader after root assignment (see the subtree-ring
	 * seam); workers read it after the ring barrier. */
	uint64_t subtree_slot_size;

	/* Page-backed routing knobs (mirror the prism.centroid_* GUCs), so
	 * phase-3 workers build a PrismIndexBase that routes identically to
	 * the query path. fastscan_bits is the FASTSCAN centroid bit width
	 * (base.fastscan when the centroid format is FASTSCAN; 0 otherwise). */
	float centroid_error_scale;
	float centroid_beam_scale;
	int	  fastscan_bits;

	/* Published by the leader after the streaming tree write: the
	 * centroid-tree root block (workers' phase-3
	 * PrismIndexBase.first_centroid) and the tree depth (base.nlevels). The
	 * tree itself lives only on pages.
	 */
	BlockNumber first_centroid;
	uint8_t		nlevels;

	/* Published by the leader before phase 3: the first posting-head block.
	 * Cluster c's head is formula-derived (prism_leaf_head_blkno), so workers
	 * map a routed head block back to its leaf arithmetically
	 * (prism_route_head_to_leaf) — no O(nlist) head array. */
	BlockNumber first_posting;
} PrismBuildShared;

/* ----------------------------------------------------------------
 * K-means sampling: per-worker sample slots in DSM
 *
 * Layout: [sample_counts[nparticipants]] [rows_seen[nparticipants]]
 *         [candidates[nparticipants]] then
 *         [samples[worker_id][max_per_worker * dim]] packed.
 * ---------------------------------------------------------------- */

typedef struct PrismDsmSamples
{
	uint32_t  nparticipants;
	uint32_t  max_per_worker;
	Dimension dim;
	/* counts[nparticipants] (rows kept), then MAXALIGN'd
	 * seen[nparticipants] (live rows the sampling scan visited; kept < seen
	 * means the sample is a strict subset of the table -- 64-bit, since a
	 * participant's scan share is unbounded and a wrapped counter would
	 * silently flip the refine gate), then candidates[nparticipants] (rows
	 * each reservoir drew from), then the per-worker sample blocks
	 * (samples[worker][max_per_worker * dim]) packed right after. */
	uint32_t counts[];
} PrismDsmSamples;

static inline uint32_t *
prism_dsm_sample_counts(PrismDsmSamples *s)
{
	return s->counts;
}

static inline uint64_t *
prism_dsm_sample_seen(PrismDsmSamples *s)
{
	return (uint64_t *)MAXALIGN(s->counts + s->nparticipants);
}

static inline uint64_t *
prism_dsm_sample_candidates(PrismDsmSamples *s)
{
	return prism_dsm_sample_seen(s) + s->nparticipants;
}

static inline float *
prism_dsm_worker_samples(PrismDsmSamples *s, int worker_id)
{
	/* The sample blocks begin after counts[], seen[] and candidates[]. */
	float *samples = (float *)(prism_dsm_sample_candidates(s) +
							   s->nparticipants);
	return samples + (size_t)worker_id * s->max_per_worker * s->dim;
}

static inline Size
prism_dsm_samples_size(
		int nparticipants, uint32_t max_per_worker, Dimension dim)
{
	Size sz = offsetof(PrismDsmSamples, counts);
	sz += (Size)nparticipants * sizeof(uint32_t);
	sz = MAXALIGN(sz);
	sz += (Size)nparticipants * 2 * sizeof(uint64_t);
	sz += (Size)nparticipants * max_per_worker * dim * sizeof(float);
	return sz;
}

/* ----------------------------------------------------------------
 * Root assignments: per-worker uint32_t[max_per_worker] in DSM
 *
 * After root k-means converges, each worker stores its root
 * assignments here. Used to filter samples during child k-means.
 * ---------------------------------------------------------------- */

typedef struct PrismDsmRootAssign
{
	uint32_t nparticipants;
	uint32_t max_per_worker;
	/* assignments[worker][max_per_worker] packed contiguously. */
	uint32_t assignments[];
} PrismDsmRootAssign;

static inline uint32_t *
prism_dsm_root_assignments(PrismDsmRootAssign *ra, int worker_id)
{
	return ra->assignments + (size_t)worker_id * ra->max_per_worker;
}

static inline Size
prism_dsm_root_assign_size(int nparticipants, uint32_t max_per_worker)
{
	Size sz = offsetof(PrismDsmRootAssign, assignments);
	sz += (Size)nparticipants * max_per_worker * sizeof(uint32_t);
	return sz;
}

/* ----------------------------------------------------------------
 * K-means shared centroids in DSM
 *
 * centroids[nlist * dim] + norms_c[nlist]
 * Written by leader between barriers, read by workers during
 * assignment.
 * ---------------------------------------------------------------- */

static inline Size
prism_dsm_centroids_size(uint32_t nlist, Dimension dim)
{
	return (Size)nlist * dim * sizeof(float) + (Size)nlist * sizeof(float);
}

static inline float *
prism_dsm_centroids(char *base)
{
	return (float *)base;
}

/* ----------------------------------------------------------------
 * Child subtrees: per-root-child HKMeansResult blobs in DSM
 *
 * After the root k-means splits the samples into fan_out groups, each group's
 * subtree is built independently and written, as a contiguous HKMeansResult,
 * into a fixed-size slot. The batched streaming build keeps only a bounded
 * ring of nparticipants slots resident (each participant owns slot
 * participant_id; the leader streams each batch to pages before the next batch
 * reuses the ring), so the region is O(nparticipants * slot_size), independent
 * of the partition count. The leader sizes the slot only after root
 * assignment -- a subtree can never hold more leaves than its child's
 * samples, which caps the slot far below the analytic worst case -- and
 * creates the ring as its own segment then (the subtree-ring seam below);
 * the slot size travels in PrismBuildShared.subtree_slot_size.
 * ---------------------------------------------------------------- */

static inline Size
prism_dsm_child_subtrees_size(uint32_t nslots, uint64_t slot_size)
{
	return (Size)nslots * (Size)slot_size;
}

static inline char *
prism_dsm_child_subtree(char *base, uint32_t slot, uint64_t slot_size)
{
	return base + (Size)slot * (Size)slot_size;
}

/*
 * Worst-case leaf count for a tree targeting `nlist` leaves at this fan_out:
 * fan_out^nlevels (clamped to >= nlist). The exact leaf count isn't known
 * until k-means runs, so the parallel build uses this to size its DSM regions
 * up front, then narrows to the real tree->nleaves afterward.
 *
 * Accumulating in 64 bits keeps a product past UINT32_MAX an error rather
 * than a truncation: every DSM region is sized from this, so a wrapped count
 * describes a smaller tree than the one being built. The reloption bounds
 * keep the product under 2^32 today, which is what makes the ceiling a
 * guard on those bounds rather than a limit callers meet.
 */
static inline uint32_t
prism_max_nlist(uint32_t nlist, uint32_t fan_out)
{
	uint32_t nlevels   = vs_hkmeans_nlevels(nlist, fan_out);
	uint64_t max_nlist = 1;
	for (uint32_t l = 0; l < nlevels; l++)
	{
		max_nlist *= fan_out;
		if (max_nlist > UINT32_MAX)
			vs_error(
					"prism: %u levels at fan_out %u reach %" PRIu64
					" leaves, past the largest addressable count "
					"(nlist %u); decrease fan_out or nlist",
					nlevels,
					fan_out,
					max_nlist,
					nlist);
	}
	return max_nlist < nlist ? nlist : (uint32_t)max_nlist;
}

static inline float *
prism_dsm_norms_c(char *base, uint32_t nlist, Dimension dim)
{
	/* norms_c[nlist] sits right after centroids[nlist * dim]. */
	return prism_dsm_centroids(base) + (size_t)nlist * dim;
}

/* ----------------------------------------------------------------
 * K-means per-worker accumulators in DSM
 *
 * Per worker: centroid_sums[nlist * dim] + centroid_cnts[nlist]
 *             + cost (1 float)
 * ---------------------------------------------------------------- */

static inline Size
prism_dsm_km_worker_size(uint32_t nlist, Dimension dim)
{
	return (Size)nlist * dim * sizeof(float) + (Size)nlist * sizeof(uint32_t) +
		   sizeof(float);
}

static inline Size
prism_dsm_km_workers_size(int nparticipants, uint32_t nlist, Dimension dim)
{
	return (Size)nparticipants * prism_dsm_km_worker_size(nlist, dim);
}

static inline float *
prism_dsm_km_worker_sums(
		char *base, uint32_t nlist, Dimension dim, int worker_id)
{
	return (float *)(base +
					 (size_t)worker_id * prism_dsm_km_worker_size(nlist, dim));
}

static inline uint32_t *
prism_dsm_km_worker_cnts(
		char *base, uint32_t nlist, Dimension dim, int worker_id)
{
	/* cnts[nlist] sits right after sums[nlist * dim]. */
	return (uint32_t *)(prism_dsm_km_worker_sums(base, nlist, dim, worker_id) +
						(size_t)nlist * dim);
}

static inline float *
prism_dsm_km_worker_cost(
		char *base, uint32_t nlist, Dimension dim, int worker_id)
{
	/* cost sits right after cnts[nlist]. */
	return (float *)(prism_dsm_km_worker_cnts(base, nlist, dim, worker_id) +
					 nlist);
}

/* ----------------------------------------------------------------
 * Per-worker posting output in DSM
 *
 * active[nlist] per worker, packed contiguously: a flag per cluster marking
 * which lists this worker wrote into.
 * ---------------------------------------------------------------- */

static inline Size
prism_dsm_worker_output_size(uint32_t nlist, int nparticipants)
{
	return (Size)nparticipants * nlist * sizeof(bool);
}

static inline bool *
prism_dsm_worker_active(char *base, uint32_t nlist, int worker_id)
{
	return (bool *)(base + (Size)worker_id * nlist * sizeof(bool));
}

/* ----------------------------------------------------------------
 * Shared callbacks — used by both leader and workers
 * ---------------------------------------------------------------- */

typedef struct SampleCbState
{
	float		  *samples;
	uint32_t	   count;
	uint64_t	   seen;	   /* rows scanned */
	uint64_t	   candidates; /* rows eligible for the sample */
	uint32_t	   max_samples;
	uint64_t	   rng; /* reservoir draws */
	Dimension	   dim;
	DistanceMetric metric;
} SampleCbState;

/*
 * Shared sampling logic, called per live tuple with a raw vector pointer (no
 * Datum) so the same code serves both back-ends. prism_build_scan feeds it:
 * the PG scan unwraps each heap tuple's Datum, the standalone scan passes its
 * in-memory vectors directly.
 */
extern void
prism_sample_cb(void *state, ItemPointerData tid, const float *vec);

/*
 * Trim the participants' samples so that every candidate row had the same
 * chance of reaching the pool. Leader-only, between the sampling scan and
 * the first read of the pool.
 */
extern void
prism_pbuild_balance_samples(PrismDsmSamples *dsm_samples, uint64_t seed);

extern void prism_km_assign_and_accumulate(
		const float	  *samples,
		uint32_t	   nsamples,
		const float	  *centroids,
		const float	  *norms_c,
		uint32_t	   nlist,
		Dimension	   dim,
		DistanceMetric metric,
		float		  *out_sums,
		uint32_t	  *out_cnts,
		float		  *out_cost);

/*
 * Build ONE root-child's subtree into `slot`. Used by the batched streaming
 * build, where each participant builds one child per batch into a ring slot
 * indexed by participant (so only nparticipants subtrees are resident) and the
 * leader streams each to pages.
 */
extern void prism_build_child_subtree(
		uint32_t			child,
		uint32_t			child_count,
		int					nparticipants,
		PrismDsmSamples	   *dsm_samples,
		PrismDsmRootAssign *dsm_ra,
		const float		   *root_cents,
		uint32_t			nlist,
		uint32_t			fan_out,
		Dimension			dim,
		DistanceMetric		metric,
		uint32_t			km_max_iterations,
		char			   *slot,
		uint64_t			slot_size);

/*
 * Per-batch leader callback for the batched subtree stream. Fired only on the
 * leader (participant 0), between the two per-batch barriers, so it can read
 * the batch's finished subtrees from the slots [0, batch_size) before they are
 * reused. children[s] is the child id whose subtree sits in slot s (the batch
 * schedule is largest-first, not sequential).
 */
typedef void (*PrismBatchCb)(
		void		   *arg,
		const uint32_t *children,
		uint32_t		batch_size,
		char		   *subtrees_base,
		uint64_t		slot_size);

/*
 * Batched subtree build shared by the leader (participant 0) and workers:
 * in ceil(km_k / nparticipants) batches, each participant clusters one root
 * child's subtree into its ring slot, then (leader only) batch_cb consumes
 * the batch -- recording its layout and spilling the blobs for the
 * leader-only streaming write that follows; two barriers per batch keep all
 * participants in lockstep. Children are scheduled largest-first (LPT, by
 * root-assigned sample count with an id tie-break): every batch runs at the
 * pace of its slowest subtree, so the skewed children go into the full
 * batches and the tail batch gets the small ones. The schedule derives from
 * shared state, so every participant computes it identically with no
 * coordination; out_child_order (leader passes a km_k buffer, workers NULL)
 * returns it so the blob replay can place each subtree at its child's
 * reserved range. Called identically by leader and workers (workers pass
 * batch_cb = NULL), so the barrier sequence matches by construction; one
 * invocation per build.
 */
extern void prism_pbuild_stream_subtrees(
		int					participant_id,
		int					nparticipants,
		PrismDsmSamples	   *dsm_samples,
		PrismDsmRootAssign *dsm_ra,
		const float		   *root_cents,
		uint32_t			km_k,
		uint32_t			nlist,
		uint32_t			fan_out,
		Dimension			dim,
		DistanceMetric		metric,
		uint32_t			km_max_iterations,
		char			   *subtrees_base,
		uint64_t			slot_size,
		Barrier			   *barrier,
		PrismBatchCb		batch_cb,
		void			   *cb_arg,
		uint32_t		   *out_child_order);

/*
 * Per-participant execution of phases 1, 2, and 2b, shared by the leader
 * (participant 0) and the workers — see the contract on the definitions in
 * parallel_build_worker.c. Each runs its phase's per-participant work and the
 * phase barrier(s); the leader-only seed/reduce in the k-means phase is gated
 * on participant_id == 0. prism_pbuild_exec_kmeans returns the iteration count
 * (for the leader's timing log).
 */
extern void prism_pbuild_exec_sampling(
		int				  participant_id,
		Relation		  heap,
		Relation		  index,
		struct IndexInfo *index_info,
		PrismBuildShared *shared,
		PrismDsmSamples	 *dsm_samples,
		Barrier			 *barrier);

extern uint32_t prism_pbuild_exec_kmeans(
		int				  participant_id,
		PrismBuildShared *shared,
		PrismDsmSamples	 *dsm_samples,
		char			 *centroids_base,
		char			 *km_workers_base,
		Barrier			 *barrier);

extern void prism_pbuild_exec_root_assign(
		int					participant_id,
		PrismBuildShared   *shared,
		PrismDsmSamples	   *dsm_samples,
		PrismDsmRootAssign *dsm_ra,
		char			   *centroids_base,
		Barrier			   *barrier);

/* ----------------------------------------------------------------
 * Full-table leaf-centroid refinement (parallel)
 *
 * A single shared accumulator (sums[nleaves*dim] + counts[nleaves]) holds the
 * per-leaf running mean for all participants -- one copy, independent of the
 * worker count, so it scales to fine nlist where per-worker accumulators would
 * not. Concurrent updates are guarded by a striped lock array owned by the
 * back-end (prism_pbuild_accum_lock/unlock); contention is low because rows
 * spread across nleaves leaves. sums accumulate in double so the refined
 * means match the serial build bit-for-bit at any table size.
 * ---------------------------------------------------------------- */

#define PRISM_REFINE_LOCK_STRIPES 256

typedef struct PrismDsmRefineAccum
{
	uint32_t  nleaves;
	Dimension dim;
	/* double sums[nleaves * dim], then uint64 counts[nleaves], packed after.
	 */
	double sums[FLEXIBLE_ARRAY_MEMBER];
} PrismDsmRefineAccum;

static inline double *
prism_dsm_refine_sums(PrismDsmRefineAccum *a)
{
	return a->sums;
}

static inline uint64_t *
prism_dsm_refine_counts(PrismDsmRefineAccum *a)
{
	return (uint64_t *)(a->sums + (size_t)a->nleaves * a->dim);
}

static inline Size
prism_dsm_refine_accum_size(uint32_t nleaves, Dimension dim)
{
	Size sz = offsetof(PrismDsmRefineAccum, sums);
	sz += (Size)nleaves * dim * sizeof(double);
	sz += (Size)nleaves * sizeof(uint64_t);
	return sz;
}

/*
 * Leaves per refine tile: the accumulator holds at most this many leaves, so
 * it is a bounded constant (cap_bytes, derived from maintenance_work_mem and
 * MaxAllocSize by the caller) rather than O(nleaves). nleaves above it just
 * means more re-scanned tiles, not a bigger allocation. The DSM region is
 * sized for this (capacity = accum->nleaves); the leader and workers derive
 * the tile count from it identically, so they stay in barrier lockstep.
 */
static inline uint32_t
prism_refine_tile_leaves(uint32_t nleaves, Dimension dim, uint64_t cap_bytes)
{
	uint64_t per_leaf = (uint64_t)dim * sizeof(double) + sizeof(uint64_t);
	uint64_t t		  = cap_bytes / (per_leaf ? per_leaf : 1);
	if (t < 1)
		t = 1;
	if (t > nleaves)
		t = nleaves;
	return (uint32_t)t;
}

/*
 * The per-refined-leaf head writer is the shared PrismLeafWriteFn from
 * posting_build.h: the leader rewrites each leaf's posting-list head with
 * the full-table pt_centroid; workers pass NULL (they never divide/write).
 */

/*
 * Refine the leaf encode references on the whole table, page-backed (one
 * pass; routing reads only the centroid pages, which refine never rewrites,
 * so the assignment is a fixed point): every row is routed exactly as the
 * query/insert do (prism_query_route k=1 over the centroid pages, head ->
 * leaf), per-leaf means
 * accumulate into the tiled DSM accumulator, and the leader rewrites each
 * leaf's head-page pt_centroid to the full-table mean. Both leader
 * (participant 0) and workers call it; gated by shared->refine so they
 * run the same barriers. The workers route with their own page-backed qs; the
 * leader passes qs == NULL (it does not scan) and a write_head callback.
 * Leaves are processed in tiles of accum->nleaves, so the accumulator stays
 * bounded regardless of nlist.
 */
extern void prism_pbuild_exec_refine_paged(
		int						participant_id,
		Relation				heap,
		Relation				index,
		struct IndexInfo	   *index_info,
		PrismBuildShared	   *shared,
		struct PrismQueryState *qs,
		BlockNumber				first_posting,
		PrismDsmRefineAccum	   *accum,
		Barrier				   *barrier,
		PrismLeafWriteFn		write_head,
		void				   *write_head_ctx);

/* Striped lock seam for the refine accumulator (back-end owns the locks). */
extern void prism_pbuild_accum_lock(PrismBuildShared *shared, uint32_t stripe);
extern void
prism_pbuild_accum_unlock(PrismBuildShared *shared, uint32_t stripe);

/*
 * Scan every vector cooperatively, invoking cb per live tuple. Back-end seam:
 * the PG implementation (parallel_backend_pg.c) drives a parallel heap scan
 * and unwraps each tuple; the standalone implementation iterates its in-memory
 * vector array. allow_sync/progress are PG table_index_build_scan flags,
 * ignored in standalone. Returns the number of heap tuples this participant
 * scanned; the posting pass accumulates those into shared->reltuples so the
 * build reports the table's true row count (index_update_stats writes it to
 * pg_class.reltuples).
 */
extern double prism_build_scan(
		Relation		  heap,
		Relation		  index,
		struct IndexInfo *indexInfo,
		PrismBuildShared *shared,
		bool			  allow_sync,
		bool			  progress,
		PrismBuildScanCb  cb,
		void			 *state);

/* ----------------------------------------------------------------
 * Worker entry point — registered with CreateParallelContext
 * ---------------------------------------------------------------- */

extern void prism_parallel_build_main(dsm_segment *seg, shm_toc *toc);

/* ----------------------------------------------------------------
 * Worker lifecycle seam — back-end-specific (parallel_backend.c for PG)
 *
 * Runtime handles for one participant. prism_pbuild_worker_attach fills it
 * when the worker joins the build; prism_pbuild_worker_detach tears it down.
 * The PG version opens the heap/index relations and reports instrumentation;
 * the standalone version takes the shared state and vectors directly and joins
 * a thread barrier.
 * ---------------------------------------------------------------- */

typedef struct PrismPBuildWorker
{
	PrismBuildShared *shared;
	Barrier			 *barrier;
	Relation		  heapRel;
	Relation		  indexRel;
	int				  worker_id;
	Dimension		  dim;
} PrismPBuildWorker;

extern void prism_pbuild_worker_attach(shm_toc *toc, PrismPBuildWorker *w);
extern void prism_pbuild_worker_detach(shm_toc *toc, PrismPBuildWorker *w);

/*
 * Page-backed phase-3 routing storage seam — back-end-specific. Workers read
 * centroid + posting head pages while routing, so each needs a VsStorage over
 * the index. PG (separate process) opens one on the worker's indexRel;
 * standalone (threads) returns the leader's shared in-memory store published
 * via prism_pbuild_publish_storage before launch. Release is a no-op for
 * standalone.
 */
extern void
prism_pbuild_publish_storage(PrismBuildShared *shared, VsStorage *s);
extern VsStorage *prism_pbuild_worker_storage(PrismPBuildWorker *w);
extern void		  prism_pbuild_worker_storage_release(VsStorage *s);

/*
 * Accumulate one worker's tuple counts into the shared state under the
 * back-end's lock (the lock lives in the back-end's derived shared struct).
 * heap_tuples is the participant's posting-scan share of the heap; the sum
 * across participants is the table's row count, returned to PostgreSQL as
 * IndexBuildResult.heap_tuples.
 */
extern void prism_pbuild_worker_add_counts(
		PrismBuildShared *shared,
		double			  indtuples,
		double			  soar_dupes,
		double			  heap_tuples);

/* ----------------------------------------------------------------
 * Leader launch/teardown seam — back-end-specific (parallel_backend.c for PG)
 *
 * prism_pbuild_launch starts the workers and blocks until the whole party has
 * attached to the phase barrier (returning false, after teardown, if none
 * started). Fewer workers can start than were planned (the launch competes
 * for the max_parallel_workers pool), so launch narrows
 * shared->nparticipants to the party that actually attached. Every phase
 * that partitions work by participant reads the count after at least one
 * barrier, which orders the narrowing write ahead of the read.
 * prism_pbuild_teardown frees the parallel context. The standalone versions
 * spawn/join threads and free the shared arena. (struct ParallelContext is
 * PostgreSQL's; standalone provides its own definition.)
 * ---------------------------------------------------------------- */

struct ParallelContext;
struct WalUsage;
struct BufferUsage;

extern void prism_pbuild_teardown(struct ParallelContext *pcxt);

/*
 * Sample-region seam. The k-means sample is the build's largest working set
 * (up to the whole memory budget), but it is dead once the subtrees are
 * clustered -- long before the posting sort claims its own budget. The PG
 * back-end therefore keeps it in a dedicated DSM segment handed back through
 * this seam right after the refine pass (the refine accumulator overlays the
 * then-dead sample region, so it rides along for free), keeping the build's
 * peak at one budget instead of stacking sample + accumulator + sort.
 * Workers attach at startup and every participant releases independently;
 * the segment is destroyed with the last detach. The standalone back-end
 * keeps the samples in its arena (it does not bound memory) and treats
 * release as a no-op.
 */
extern PrismDsmSamples *prism_pbuild_samples_attach(
		shm_toc *toc, PrismBuildShared *shared, void **seg_out);
extern void prism_pbuild_samples_release(PrismDsmSamples *samples, void *seg);

/* Subtree-ring seam: leader creates the ring (own segment) after root
 * assignment and publishes the slot size; workers attach after the ring
 * barrier; everyone releases when the subtree batches are done. */
extern char *prism_pbuild_subtree_ring_create(
		PrismBuildShared *shared,
		int				  nparticipants,
		uint64_t		  slot_size,
		void			**seg_out);
extern char *
prism_pbuild_subtree_ring_attach(PrismBuildShared *shared, void **seg_out);
extern void prism_pbuild_subtree_ring_release(void *seg);

/* Exact-internal-centroids seam: the leader serializes the exact
 * centroid collection (prism_exact_centroid_collection_write, a few MB
 * even at very large nlist) it gathered while streaming the tree, and
 * publishes it before the tree-ready barrier; workers attach after that
 * barrier and hook it into their phase-2.5/3 routing base
 * (PrismIndexBase.exact_internal). PG uses a dedicated DSM segment whose
 * handle travels in the back-end shared struct; standalone shares the
 * leader's allocation. Every participant releases when its routing is
 * done; the segment dies with the last detach. */
extern char *prism_pbuild_exact_centroids_create(
		PrismBuildShared *shared, uint64_t nbytes, void **seg_out);
extern char *
prism_pbuild_exact_centroids_attach(PrismBuildShared *shared, void **seg_out);
extern void prism_pbuild_exact_centroids_release(void *seg);

/* One histogram over the shared root assignments: out_counts[km_k] = how
 * many samples landed in each root child. Every participant derives the
 * same counts (same shared data); the leader additionally sizes the
 * subtree-ring slot from them. */
extern void prism_pbuild_count_children(
		PrismDsmSamples	   *dsm_samples,
		PrismDsmRootAssign *dsm_ra,
		int					nparticipants,
		uint32_t			km_k,
		uint32_t		   *out_counts);

/*
 * The refine accumulator overlays the (dead) sample region: same base
 * address, initialized by the leader after the last sample use and before
 * the tree-ready barrier that workers pass ahead of the refine phase.
 */
static inline PrismDsmRefineAccum *
prism_pbuild_refine_overlay(PrismDsmSamples *samples)
{
	return (PrismDsmRefineAccum *)samples;
}

extern bool prism_pbuild_launch(
		struct ParallelContext *pcxt,
		Barrier				   *barrier,
		PrismBuildShared	   *shared);

/* ----------------------------------------------------------------
 * Leader-only subtree blob store — back-end-specific spillable storage
 *
 * The PLAN pass produces every subtree exactly once; the leader appends each
 * blob here and, after computing the block layout, reads them back in the
 * same order to stream centroid + head pages -- reading a blob back costs
 * far less than re-running its clustering, and the streaming needs no
 * worker participation. The PG implementation is a BufFile temp file: small
 * blob sets stay
 * in the kernel page cache, large ones spill to pgsql_tmp, so build memory
 * stays bounded regardless of the partition count. Standalone keeps the
 * blobs in memory (in-memory engine). Sequential put/rewind/get only.
 * ---------------------------------------------------------------- */

typedef struct PrismBlobStore PrismBlobStore;

extern PrismBlobStore *prism_pbuild_blobstore_begin(void);
extern void			   prism_pbuild_blobstore_put(
				   PrismBlobStore *bs, const void *blob, uint64_t size);
extern void prism_pbuild_blobstore_rewind(PrismBlobStore *bs);
/* Read the next blob into buf (capacity max_size); returns its size. */
extern uint64_t
prism_pbuild_blobstore_get(PrismBlobStore *bs, void *buf, uint64_t max_size);
extern void prism_pbuild_blobstore_end(PrismBlobStore *bs);

/* ----------------------------------------------------------------
 * Build configuration — back-end-neutral input to the setup seam
 *
 * The fields the setup seam needs to size and populate the shared state. The
 * PG path fills this from its opclass-resolved PrismBuildParams; the
 * standalone path fills it from its own config. Keeping it neutral lets one
 * setup-seam signature serve both back-ends.
 * ---------------------------------------------------------------- */

typedef struct PrismBuildConfig
{
	Dimension			dim;
	DistanceMetric		metric;
	PrismCentroidFormat centroid_format;
	uint32_t			nlist;
	uint32_t			fan_out;
	double				soar_lambda;
	double				boundary_epsilon;
	bool				fastscan;
	/* CREATE INDEX CONCURRENTLY: take weak locks + an MVCC scan snapshot. */
	bool concurrent;
	/* Store posting-list references as float16 (PRISM_POSTING_PAGE_REF16). */
	PrismPostingReferenceFormat ref_format;
} PrismBuildConfig;

/* ----------------------------------------------------------------
 * Leader setup seam — back-end-specific (parallel_backend.c for PG)
 *
 * Leader-side runtime state: the parallel context, the shared regions, and the
 * derived sizes. prism_pbuild_setup_shared allocates and populates them (a DSM
 * segment + regions in PG, a heap arena in standalone) and fills this struct;
 * the rest of the driver consumes it. Returns false (after teardown) if the
 * back-end could not start. The WalUsage/BufferUsage fields are PG
 * instrumentation, unused in standalone.
 * ---------------------------------------------------------------- */

typedef struct PrismPBuildLeader
{
	struct ParallelContext *pcxt;
	PrismBuildShared	   *shared;
	Barrier				   *barrier;
	PrismDsmSamples		   *dsm_samples;
	/* Back-end token for releasing the sample region early (PG: the DSM
	 * segment the samples live in; standalone: NULL). */
	void			   *sample_seg;
	char			   *centroids_base;
	float			   *cents;
	char			   *km_workers_base;
	PrismDsmRootAssign *dsm_ra;
	struct WalUsage	   *walusage;
	struct BufferUsage *bufferusage;
	int					nparticipants;
	uint32_t			km_k;
	uint32_t			max_per_worker;
	Dimension			dim;
	uint32_t			nlist;
	uint64_t			rabitq_seed;
	uint32_t			fan_out;
	Size				dsm_total; /* committed DSM chunk bytes (for the
									  planned-allocation introspection line) */
} PrismPBuildLeader;

extern bool prism_pbuild_setup_shared(
		PrismPBuildLeader	   *lead,
		Relation				heap,
		Relation				index,
		const PrismBuildConfig *config,
		int						nworkers);

/*
 * Re-initialize the scan for the posting pass (the sampling pass consumed the
 * first). Back-end seam: resets the PG parallel-scan descriptor or, in
 * standalone, the work-stealing cursor.
 */
extern void prism_pbuild_rescan(Relation heap, PrismBuildShared *shared);

/* ----------------------------------------------------------------
 * Posting sort seam — cluster-keyed external sort of encoded entries.
 *
 * Back-end seam (like prism_build_scan): the PG back-end implements it with a
 * parallel tuplesort whose shared coordinator (Sharedsort) lives in the build
 * DSM; the standalone back-end with per-participant in-memory arrays merged
 * and sorted by cluster. The shared phase-3 code
 * (parallel_build_worker/leader) calls only this seam, so the posting build
 * stays bounded by maintenance_work_mem without the standalone core depending
 * on PostgreSQL's tuplesort.
 *
 * Lifecycle:
 *   leader, in setup_shared before launch:  size the DSM region with
 *       prism_pbuild_sort_shared_size(); after launch:
 * prism_pbuild_sort_shared_init(). each worker:  begin(is_leader=false) ->
 * put... -> performsort -> end. leader:       begin(is_leader=true) ->
 * performsort -> getnext... -> end. Entries are fixed-size opaque blobs sorted
 * by the uint32 cluster key. `seg` and `region` are void* to keep PostgreSQL
 * types out of the shared header (the PG impl casts seg to dsm_segment*);
 * `region` is the PRISM_DSM_KEY_SORTSHARED chunk.
 * ---------------------------------------------------------------- */
typedef struct PrismSorter PrismSorter;

extern Size prism_pbuild_sort_shared_size(int nparticipants);
extern void
prism_pbuild_sort_shared_init(void *region, int nparticipants, void *seg);
extern PrismSorter *prism_pbuild_sort_begin(
		void	*region,
		void	*seg,
		int		 participant,
		int		 nparticipants,
		bool	 is_leader,
		uint32_t entry_size,
		int		 work_mem_kb);
extern void prism_pbuild_sort_put(
		PrismSorter *sorter, uint32_t cluster, const void *entry);
extern void prism_pbuild_sort_performsort(PrismSorter *sorter);
extern bool prism_pbuild_sort_getnext(
		PrismSorter *sorter, uint32_t *cluster, const void **entry);
extern void prism_pbuild_sort_end(PrismSorter *sorter);

/*
 * Build every cluster's posting list from a populated (not yet performsorted)
 * cluster-keyed sorter. Shared by the serial build and the parallel leader:
 * performsort, then read entries grouped by cluster and write each list with a
 * single resident page builder. Cluster c's head is the formula first_posting
 * + c (a pre-extended head region); continuation pages are appended at the end
 * of the relation and chained, so no O(nlist) reserve is needed. Ends the
 * sorter.
 */
extern void prism_posting_build_lists(
		PrismSorter				   *sorter,
		VsStorage				   *storage,
		uint32_t					nlist,
		Dimension					dim,
		bool						fastscan,
		PrismPostingReferenceFormat ref_format,
		const RaBitQParams		   *rq_params,
		BlockNumber					first_posting);

/* ----------------------------------------------------------------
 * Parallel build entry — shared driver (parallel_build_leader.c)
 *
 * Runs sampling + k-means + the bounded streaming posting build over the heap
 * (its vectors) into storage, returning the centroid tree and per-list posting
 * heads. Returns false if parallelism could not start, so the caller falls
 * back to a serial build. The PG caller fills config from its resolved build
 * params; the standalone caller fills it from its index config.
 *
 * prog is the build-progress reporting seam (phases + % to
 * pg_stat_progress_create_index, per-phase stats under prism.log_build_stats).
 * The PG caller passes its PrismBuildProgress so the parallel phases surface
 * the same way the serial ones do; the standalone caller passes NULL (the seam
 * is a no-op stub there).
 * ---------------------------------------------------------------- */

struct PrismBuildProgress; /* index/build_progress.h */

extern bool do_parallel_build(
		Relation				   heap,
		Relation				   index,
		struct IndexInfo		  *index_info,
		const PrismBuildConfig	  *config,
		VsStorage				  *storage,
		struct PrismBuildProgress *prog,
		/* No in-RAM tree is materialized; the streamed tree's shape (leaf
		 * count + depth) comes back through these for the caller's metadata
		 * write. *out_nlist == 0 means the heap had no indexable rows. */
		uint32_t *out_nlist,
		uint8_t	 *out_tree_nlevels,
		double	 *out_heap_tuples,
		double	 *out_indtuples,
		double	 *out_soar_dupes,
		/* The build routes page-backed, so it writes the centroid pages +
		 * heads into `storage` before the scan and computes the global mean;
		 * *out_global_mean is the (owned) mean the centroid pages encode
		 * against, so the caller's metadata write matches. May be NULL. */
		float **out_global_mean,
		/* The posting-head base: cluster c's head is
		 * prism_leaf_head_blkno(*out_first_posting, c, stride).
		 * Callers that need to locate head pages after the build (e.g. the
		 * standalone driver + its tests) capture it; may be NULL. */
		BlockNumber *out_first_posting);

#endif /* PRISM_PARALLEL_BUILD_H */
