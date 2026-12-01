/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * index_build.h - Shared index build utilities
 *
 * Generic helpers for building prism indexes, usable from both the
 * PostgreSQL IAM build and the standalone CLI. All functions operate on the
 * VsStorage abstraction and (where a tree is materialized at all) the
 * HKMeansResult tree.
 *
 * The routing tree is the centroid tree: the hierarchy of centroid pages
 * that routes queries and inserts down to the posting lists. These are the
 * builders that write it straight to pages.
 *
 * Who runs what: the build has a serial shape and a parallel shape, and
 * this header serves both.
 *
 *   Serial (PostgreSQL backend or standalone thread):
 *     prism_serial_tree_plan   clusters the sample and records the nodes;
 *     prism_serial_tree_write  replays the nodes into centroid and head pages.
 *
 *   Parallel (leader + N workers; see parallel_build.h for the barrier
 *   choreography). Clustering is divided by ROOT CHILD: after the
 *   cooperative sampling scan and the barrier-synchronized root k-means,
 *   the root's children are scheduled largest-first in batches of
 *   nparticipants, and each participant clusters one child's subtree per
 *   batch into its slot of a bounded DSM ring. Page writing is NOT
 *   divided: between the batch barriers the leader alone consumes each
 *   batch (recording layout counts, spilling the subtree blobs), and after
 *   the last batch the leader alone streams every page --
 *     prism_routing_subtree_write  writes one worker-built subtree's pages
 *                                at its reserved block range and maps its
 *                                local leaves into the global leaf index
 *                                space (leaf_offset = prefix sum of the
 *                                preceding children's leaf counts);
 *     prism_centroid_write_node    writes the root page above the subtree
 *                                roots.
 *   The posting scan that follows is cooperative again (workers route and
 *   encode into a shared sort; the leader merges), but that machinery
 *   lives in posting_build.h / parallel_build.h, not here.
 *
 *   The standalone in-RAM build (no paging) uses prism_write_centroid_tree
 *   directly on a fully materialized tree.
 */

#ifndef PRISM_INDEX_BUILD_H
#define PRISM_INDEX_BUILD_H

struct PrismBlobStore;
struct PrismBuildConfig;
struct PrismIndexBase;
#include <stdint.h>

#include "algo/hkmeans.h"
#include "core/types.h"
#include "index/centroid_build.h"
#include "index/centroid_page.h"
#include "index/centroid_search.h" /* PrismExactInternalCentroids */
#include "index/posting_page.h"
#include "index/storage.h"
#include "quant/rabitq.h"

/* ----------------------------------------------------------------
 * Exact internal-centroid collection (build-time routing accuracy)
 *
 * While the centroid tree streams to pages, the writer collects every
 * INTERNAL node's float centroids — the exact values the pages' RaBitQ
 * codes were encoded from — keyed by (page, entry). The build descent
 * then scores the internal levels exactly through the
 * PrismCentroidSearchState.exact_internal hook instead of the 1-bit
 * estimates; the leaf level keeps the estimates and is exact-re-ranked
 * per row via the head pages' full-precision pt_centroids.
 *
 * Addressing: internal and leaf-parent pages interleave in the centroid
 * region (the serial write is post-order, the parallel write packs per
 * subtree), so a single flat formula over the region would also carry
 * the — vastly more numerous — leaf entries. Instead a per-page offset
 * array maps each region page to the first slot of a dense
 * internal-entry array (PRISM_EXACT_INTERNAL_NONE for leaf-parent pages).
 * Within a node, entry e lands on page e / stride at page index
 * e % stride, where stride is the format's fixed page capacity
 * (prism_centroid_max_entries_fmt) — the exact packing every centroid
 * writer uses, and each node starts on a fresh reserved page.
 *
 * Size: internal entries number nnodes - 1 (every non-root node is one
 * parent entry), ~nlist / fan_out — a few thousand × dim floats even at
 * very large nlist.
 * ---------------------------------------------------------------- */
typedef struct PrismExactCentroidCollector
{
	Dimension	dim;
	BlockNumber base;	  /* first block of the centroid-page region */
	uint32_t	npages;	  /* region length in pages */
	uint32_t	stride;	  /* entries per full page for the format */
	uint32_t   *page_off; /* [npages] first slot per page (or NONE) */
	float	   *cents;	  /* [cap * dim] collected centroids */
	uint32_t	nslots;
	uint32_t	cap;
	/* Collection budget: when the packed centroids would exceed it the
	 * collector latches overflowed, releases its arrays, and the
	 * collection/view degrade to empty — the build descent falls back to
	 * estimate-scored internal levels instead of allocating unbounded
	 * memory under adversarial nlist/fan_out configurations. */
	uint64_t max_bytes;
	bool	 overflowed;
	/* Dedicated context owning page_off and cents, created at init as
	 * a child of the caller's (build-scoped) current context. add_node
	 * grows cents during tree streaming, which runs inside a
	 * pass-scoped scratch context that dies before the collector's
	 * consumers (the build's encode scan and refine pass), so every
	 * collector allocation goes to this context — and cleanup is a
	 * single context delete, so nothing can dangle or double-free. */
	VsMemCtx ctx;
} PrismExactCentroidCollector;

/*
 * Whether a build collects exact internal centroids: only multi-level
 * trees have internal levels to score, and only the estimated centroid
 * formats gain anything (FLOAT/HALF descents already score exactly).
 * Shared by the serial and parallel builds so the two cannot drift.
 */
static inline bool
prism_exact_centroid_enabled(uint32_t nlevels, PrismCentroidFormat fmt)
{
	return nlevels >= 2 && (fmt == PRISM_CENTROID_FMT_RABITQ ||
							fmt == PRISM_CENTROID_FMT_FASTSCAN);
}

/*
 * Collection budget from the build's memory budget (KB): an eighth —
 * the collection is small (~nlist / fan_out centroids) next to the
 * sort buffers, so the fraction only matters as a cap under
 * adversarial nlist/fan_out. 0 (standalone default) means unbounded.
 */
static inline uint64_t
prism_exact_centroid_budget(uint64_t work_mem_kb)
{
	return work_mem_kb > 0 ? work_mem_kb * 1024 / 8 : UINT64_MAX;
}

/*
 * Estimated collection size for a planned tree shape: the collected
 * slots are every non-root node, a geometric series over the levels
 * that sums to roughly nlist / (fan_out - 1), off only by per-level
 * rounding. Known from the build parameters alone, so an under-budget
 * configuration can be reported at build start and the collector can
 * pre-size its array; the collector still enforces the budget against
 * the real size at collection time.
 */
static inline uint64_t
prism_exact_centroid_expected_slots(uint64_t nlist, uint32_t fan_out)
{
	return (fan_out > 1) ? nlist / (fan_out - 1) + 1 : nlist;
}

static inline uint64_t
prism_exact_centroid_expected_bytes(
		uint64_t nlist, uint32_t fan_out, Dimension dim)
{
	return prism_exact_centroid_expected_slots(nlist, fan_out) * dim *
		   sizeof(float);
}

/* expected_slots pre-sizes the centroid array (0 = small default);
 * pass prism_exact_centroid_expected_slots for the planned shape so
 * growth is a rounding case, not the normal path. */
void prism_exact_centroid_collector_init(
		PrismExactCentroidCollector *c,
		Dimension					 dim,
		PrismCentroidFormat			 fmt,
		BlockNumber					 base,
		uint32_t					 npages,
		uint64_t					 max_bytes,
		uint64_t					 expected_slots);

/* Collect one internal node's centroids, written at first_blk. */
void prism_exact_centroid_collector_add_node(
		PrismExactCentroidCollector *c,
		BlockNumber					 first_blk,
		const float					*cents,
		uint32_t					 n);

void prism_exact_centroid_collector_cleanup(PrismExactCentroidCollector *c);

/* View straight over the collector's arrays (same-process use). */
void prism_exact_centroid_view(
		const PrismExactCentroidCollector *c,
		PrismExactInternalCentroids		  *view);

/*
 * Collection (de)serialization: the collector's sealed output, in the
 * transport format described in index_build.c, for publishing to the
 * parallel workers through the back-end seam (DSM segment / shared
 * allocation). A NULL collector yields a valid empty collection whose
 * view never matches any page (the hook stays inert) — used when
 * collection is off, e.g. for exact centroid formats (FLOAT/HALF
 * score exactly already).
 */
uint64_t
prism_exact_centroid_collection_size(const PrismExactCentroidCollector *c);
void prism_exact_centroid_collection_write(
		const PrismExactCentroidCollector *c, void *collection);
void prism_exact_centroid_collection_view(
		const void *collection, PrismExactInternalCentroids *view);

/* ----------------------------------------------------------------
 * Build statistics — shared between standalone and PG builds
 * ---------------------------------------------------------------- */

typedef struct PrismBuildStats
{
	/* Phase timings (milliseconds) */
	double ms_total;	/* total build time */
	double ms_sample;	/* sampling vectors for clustering */
	double ms_kmeans;	/* hierarchical k-means clustering */
	double ms_refine;	/* full-table leaf-centroid refinement */
	double ms_setup;	/* RaBitQ params, centroid rotation, etc */
	double ms_posting;	/* posting build total (parallel + merge) */
	double ms_parallel; /* parallel encode+write phase */
	double ms_merge;	/* serial partial page merge */
	double ms_centroid; /* writing centroid pages */

	/* Posting merge stats */
	uint32_t nworkers;
	uint32_t total_pages;
	uint32_t merge_input;
	uint32_t merge_output;
} PrismBuildStats;

void prism_build_stats_print(const PrismBuildStats *s);

/* ----------------------------------------------------------------
 * Centroid layout + write
 * ---------------------------------------------------------------- */

/*
 * Compute the block layout for centroid pages in a BFS tree.
 *
 * Assigns sequential block numbers to each BFS node's centroid
 * pages, starting at first_blkno. Each node gets
 * ceil(nchildren / max_entries) pages.
 *
 * node_first_blkno must have space for tree->nnodes entries.
 * Returns the next available block number after all centroid pages.
 */
BlockNumber prism_compute_centroid_layout(
		const HKMeansResult *tree,
		uint32_t			 max_entries,
		BlockNumber			 first_blkno,
		BlockNumber			*node_first_blkno);

/*
 * Write centroid pages for all BFS nodes in the tree.
 *
 * Iterates the tree in BFS order, encoding each node's centroids
 * and writing them to pages via the storage abstraction. Leaf
 * nodes get PRISM_CENTROID_FLAG_LEAF; internal nodes get child_blkno
 * pointers from node_first_blkno. Leaf entry j of a node gets the
 * formula-derived posting head posting_base + node->first_leaf + j
 * (no O(nlist) posting-head array).
 *
 * posting_base may be InvalidBlockNumber (centroid-only build without
 * posting lists). head_stride is the head region's stride
 * (prism_posting_reference_pages(dim) for the paged layout, 1 when child_blkno
 * is a plain leaf index as in the standalone in-RAM build).
 */
/*
 * pt_centroids: optional P^T * centroid array [nlist * dim] for leaf
 * entries, stored alongside routing data. NULL to skip.
 * collector: optional exact internal-centroid collection (NULL to skip).
 */
void prism_write_centroid_tree(
		VsStorage					*storage,
		const HKMeansResult			*tree,
		Dimension					 dim,
		uint32_t					 fan_out,
		uint8_t						 level_offset,
		PrismCentroidFormat			 centroid_format,
		const RaBitQParams			*rq_params,
		const float					*global_mean,
		BlockNumber					 posting_base,
		uint32_t					 head_stride,
		const BlockNumber			*node_first_blkno,
		const float					*pt_centroids,
		PrismExactCentroidCollector *collector);

/* ----------------------------------------------------------------
 * Streaming (page-backed) centroid-tree build
 *
 * Builds the hierarchical k-means tree top-down (DFS) and streams centroid
 * pages straight to storage, never materializing the whole tree in RAM. Peak
 * memory is the caller's sample buffer + an O(fan_out*depth*dim) recursion
 * stack; the whole tree would be O(nlist*dim). Runs as two passes over the
 * same recursion: a PLAN pass that clusters the sample once -- recording
 * each node's clustering into the caller's blob store -- and reports the
 * tree shape without writing; then a WRITE pass that replays the recorded
 * nodes and emits the pages. Posting-list heads are formula-derived from
 * the global leaf index, so the plan only sizes the page layout.
 *
 * These two entry points are the SERIAL build's whole clustering story
 * (single process, no barriers). The parallel build divides the same work
 * differently -- workers cluster per-root-child subtrees and only the
 * leader writes pages, via prism_routing_subtree_write below -- but both
 * shapes produce the identical page layout: reserved centroid blocks
 * first, then the head region at first_posting, heads formula-derived.
 *
 * global_mean (the encoder centering) must be known before any page is
 * written; the PLAN pass reports the mean of the leaf centroids
 * (plan.leaf_mean) for that. The anchor is the leaf-centroid mean, not the
 * per-vector sample mean: it centers the quantization on what the tree
 * actually stores, and the quality of every centroid and posting code
 * depends on it.
 * ---------------------------------------------------------------- */

/*
 * Write one tree node's centroid page(s) in the node's format (fastscan or
 * encoder-based). child_count is the non-leaf entries' child capacity;
 * pass 0 for leaf-parent nodes. collector (optional, may be NULL) receives
 * the node's exact float centroids when the node is internal (no
 * PRISM_CENTROID_FLAG_LEAF in flags).
 */
void prism_centroid_write_node(
		VsStorage					*storage,
		Dimension					 dim,
		const float					*cents,
		uint32_t					 n,
		PrismCentroidFormat			 fmt,
		uint8_t						 level,
		uint16_t					 flags,
		uint16_t					 child_count,
		const struct RaBitQParams	*rq_params,
		const float					*global_mean,
		const BlockNumber			*child_blks,
		const float					*leaf_pt,
		BlockNumber					 blkno,
		PrismExactCentroidCollector *collector);

typedef struct PrismStreamTreePlan
{
	uint32_t nleaves;
	uint32_t nlevels;
	uint32_t centroid_pages; /* pages the write pass will emit */
	float	*leaf_mean;		 /* [dim] unweighted mean of the leaf centroids
							  * (vs_alloc; caller frees with vs_free) */
} PrismStreamTreePlan;

/*
 * PLAN pass: cluster the sample and report the tree shape (leaf count,
 * depth, centroid page count, leaf-centroid mean) without writing anything.
 * Returns false on k-means failure.
 */
/*
 * Reserve the fixed page layout: extend the relation so blocks
 * [0, end_blkno) exist before any is written. vs_storage_extend extends BY
 * npages; the count doubles as the absolute layout end only because the
 * relation holds nothing but the meta-page slot yet -- the reserved layout
 * (heads at prism_leaf_head_blkno) silently shifts if a page ever sneaks in
 * before this point, so the invariant is pinned here.
 */
static inline void
prism_build_reserve_layout(VsStorage *storage, BlockNumber end_blkno)
{
	BlockNumber ext_base = vs_storage_extend(storage, end_blkno);
	Assert(ext_base == 0 || ext_base == InvalidBlockNumber);
	(void)ext_base;
}

bool prism_routing_tree_plan(
		const float				   *vectors,
		uint32_t					nvecs,
		Dimension					dim,
		uint32_t					nlist,
		uint32_t					fan_out,
		DistanceMetric				metric,
		PrismCentroidFormat			format,
		PrismPostingReferenceFormat ref_format,
		const KMeansOptions		   *opts,
		struct PrismBlobStore	   *store,
		PrismStreamTreePlan		   *out);

/*
 * Per-leaf callback fired during the write pass, once per leaf, with the
 * leaf's global index and its float centroid (still resident at that moment).
 * The build uses it to write each posting-list head page carrying pt_centroid
 * = P^T*centroid — the exact encode reference — which cannot be recovered from
 * a compressed centroid page afterward. May be NULL.
 */
typedef void (*PrismStreamLeafCb)(
		void *arg, uint32_t leaf, const float *centroid);

/*
 * WRITE pass: replay the recorded tree and stream the
 * centroid pages to `storage` via on-demand block allocation (post-order, root
 * last). Leaf c's head is prism_leaf_head_blkno(first_posting, c, stride),
 * and on_leaf (if set) fires per leaf so the caller can write that leaf's
 * head page from the resident float centroid. Centroid pages occupy reserved
 * blocks [first_centroid, first_centroid + plan.centroid_pages) post-order
 * (root last), and posting heads live in the far posting area — so the caller
 * must pre-extend the relation to cover both before calling. Returns the root
 * block (the value the metadata page's first_centroid must carry), or
 * InvalidBlockNumber on failure.
 */
BlockNumber prism_routing_tree_write(
		VsStorage					*storage,
		uint32_t					 nvecs,
		Dimension					 dim,
		DistanceMetric				 metric,
		uint32_t					 nlist,
		uint32_t					 fan_out,
		PrismCentroidFormat			 format,
		PrismPostingReferenceFormat	 ref_format,
		const RaBitQParams			*rq_params,
		const float					*global_mean,
		struct PrismBlobStore		*store,
		BlockNumber					 first_posting,
		BlockNumber					 first_centroid,
		PrismStreamLeafCb			 on_leaf,
		void						*on_leaf_arg,
		PrismExactCentroidCollector *collector);

/* Keep config alive through replay and routing. The caller owns leaf_mean;
 * the tree owns the replay data and exact centroids. */
typedef struct PrismSerialTree
{
	const struct PrismBuildConfig *config;
	uint32_t					   nsamples;
	PrismStreamTreePlan			   plan;
	struct PrismBlobStore		  *nodes;
	BlockNumber					   first_posting;
	BlockNumber					   layout_end;
	BlockNumber					   root;
	PrismExactCentroidCollector	   exact;
	PrismExactInternalCentroids	   exact_view;
	bool						   has_exact;
} PrismSerialTree;

bool prism_serial_tree_plan(
		PrismSerialTree				  *tree,
		const struct PrismBuildConfig *config,
		const float					  *samples,
		uint32_t					   nsamples,
		const KMeansOptions			  *opts);
bool prism_serial_tree_write(
		PrismSerialTree	   *tree,
		VsStorage		   *storage,
		const RaBitQParams *params,
		uint64_t			work_mem_kb);
void prism_serial_tree_init_router(
		PrismSerialTree		  *tree,
		struct PrismIndexBase *router,
		VsStorage			  *storage,
		RaBitQParams		  *params,
		uint64_t			   seed,
		int					   fastscan_bits);
void prism_serial_tree_cleanup(PrismSerialTree *tree);

/*
 * Stream one already-built subtree (an HKMeansResult a parallel worker
 * clustered into its ring slot, then spilled through the blob store) to
 * centroid pages at its reserved block range,
 * BFS layout (subtree root at first_block). Leader-only: workers cluster,
 * the leader writes -- it calls this once per root child, replaying the
 * blobs in the batch-schedule order while placing each at the child's own
 * reserved range, so the whole tree is never materialized as one blob and
 * page writing needs no cross-process coordination.
 *
 * The caller supplies the subtree's coordinates in the global layout, both
 * prefix sums over the preceding children (from the PLAN pass's per-child
 * counts): first_block for the block range, and leaf_offset for the leaf
 * index space -- leaf local_leaf is leaf leaf_offset + local_leaf of the
 * head region (formula-derived, prism_leaf_head_blkno). level_offset places
 * the subtree's relative node levels at their absolute tree depth (1 under the
 * root). on_leaf fires per leaf with its float centroid so the caller can
 * write the head page. Returns the subtree root block (== first_block).
 */
BlockNumber prism_routing_subtree_write(
		VsStorage					*storage,
		const HKMeansResult			*subtree,
		Dimension					 dim,
		DistanceMetric				 metric,
		uint32_t					 fan_out,
		uint8_t						 level_offset,
		PrismCentroidFormat			 format,
		PrismPostingReferenceFormat	 ref_format,
		const RaBitQParams			*rq_params,
		const float					*global_mean,
		BlockNumber					 first_posting,
		uint32_t					 leaf_offset,
		BlockNumber					 first_block,
		PrismStreamLeafCb			 on_leaf,
		void						*on_leaf_arg,
		PrismExactCentroidCollector *collector);

#define PRISM_MIN_FAN_OUT 2
#define PRISM_MAX_FAN_OUT UINT8_MAX

/*
 * Auto-tune fan_out from nlist.
 *
 * When fan_out equals default_fan_out, derive a value that gives a
 * balanced tree with ~nlist leaves. Uses sqrt for moderate nlist,
 * cbrt for large nlist (> 65536). When fan_out has been
 * explicitly set (differs from default), it is returned unchanged
 * (capped to nlist if larger).
 */
uint32_t
prism_auto_fan_out(uint32_t fan_out, uint32_t nlist, uint32_t default_fan_out);

/*
 * Default value of the target_pages index setting: posting pages a list
 * should rest at. The target is in pages because a probe's cost is pages
 * read -- a list thinner than a page still costs the page.
 *
 * Lives here, not with the other reloption bounds, so the value the option
 * registers as its default and the value used for an index that sets no
 * options cannot drift apart.
 */
#define PRISM_DEFAULT_TARGET_PAGES 3

/*
 * Floor on the per-list target, in entries: a centroid is only as good as
 * the number of points it was fit from, which is independent of how those
 * points pack into pages. Binds at high dimension, where a page holds few
 * entries.
 *
 * Distinct from the build's k-means training samples per list (build.c,
 * parallel_backend.c), which sizes the sample region; they share a value
 * but must stay independently tunable.
 */
#define PRISM_MIN_ENTRIES_PER_LIST 256

/*
 * Target vectors per posting list at a given dimension:
 *
 *   max(target_pages * entries_per_page(dim), PRISM_MIN_ENTRIES_PER_LIST)
 *
 * target_pages is the index's setting, or 0 to use its default.
 * Entries per page is the continuation-page capacity; a list's first page
 * holds fewer, carrying the float encode reference.
 *
 * The single source of truth for the intended list size: prism_auto_nlist
 * derives nlist from it, prism_target_entries_per_list inverts that.
 */
uint32_t prism_target_entries_per_dim(Dimension dim, uint32_t target_pages);

/*
 * Auto-tune nlist from a (possibly estimated) vector count: ~one list per
 * prism_target_entries_per_dim(dim, target_pages) vectors, floored at
 * sqrt(count) so small tables still get enough lists to build. Used by every
 * build path when nlist is not set explicitly. The count source differs by
 * back-end (reltuples / heap-block estimate in PostgreSQL, the in-memory
 * vector count standalone). Back-ends clamp the result to their own nlist
 * ceiling.
 */
uint32_t prism_auto_nlist(double count, Dimension dim, uint32_t target_pages);

/*
 * Vectors per posting list at a given row count -- the resting size that
 * maintenance should aim each list at.
 *
 * Above the dimension's target squared it is that target; below, the sqrt
 * floor in prism_auto_nlist takes over and the size is ~sqrt(count),
 * growing with the dataset. Hence a function, not a bare constant.
 *
 * Pass nlist 0 to derive the count from prism_auto_nlist. A non-zero nlist
 * is used as given -- a direct caller can ask "entries per list if there
 * were this many lists." PostgreSQL maintenance does not pass the reloption:
 * honouring it would make a grown index never reach the split trigger, so
 * resolve_target_entries() always passes 0.
 */
uint32_t prism_target_entries_per_list(
		double count, uint32_t nlist, Dimension dim, uint32_t target_pages);

/*
 * Find secondary cluster by plain distance (2nd-nearest centroid),
 * given a distance-sorted candidate list (e.g. from a tree beam
 * descent). The nearest candidate that is not primary_cluster is the
 * 2nd-nearest centroid.
 *
 * Returns the secondary cluster index, or primary_cluster if the gap
 * ratio exceeds epsilon (no replication needed).
 * gap_ratio = (dist_2nd - dist_primary) / |dist_primary|
 */
uint32_t prism_find_secondary_cluster(
		const uint32_t *cand_leaves,
		const Distance *cand_dists,
		uint32_t		ncand,
		uint32_t		primary_cluster,
		Distance		primary_dist,
		double			epsilon);

/*
 * Find secondary cluster via SOAR (Spilling with Orthogonality-
 * Amplified Residuals).
 *
 * Computes the orthogonality-amplified distance for each searched centroid:
 *   OA(vec, c) = ||vec - c||^2 + lambda * dot(vec - c, r)^2
 * where r is the normalized residual from the primary centroid, and returns
 * the centroid minimizing OA distance (excluding primary). When lambda=0 this
 * degenerates to the standard 2nd-nearest.
 *
 * The search set is `count` leaves: the ids cand_leaves[0..count) when
 * cand_leaves is non-NULL (the beam-descent candidates — O(count)), otherwise
 * a full scan of leaves 0..count (pass count = nleaves). The candidate form is
 * used in production because the SOAR optimum is always among the nearest
 * leaves, so the result is unchanged while scaling to large nlist; NULL is for
 * callers/tests that want the exhaustive scan.
 */
uint32_t prism_find_soar_secondary(
		const float	   *vec,
		const float	   *leaf_centroids,
		const uint32_t *cand_leaves,
		uint32_t		count,
		Dimension		dim,
		uint32_t		primary_cluster,
		const float	   *normalized_residual,
		double			lambda);

#endif /* PRISM_INDEX_BUILD_H */
