/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_standalone.c - Unit tests for standalone index, query, and API
 *
 * Tests the full pipeline: build index → create query context → query
 * → verify results. Exercises api.c, index.c, and query.c.
 */

#include <math.h>
#include <string.h>
#include <time.h>

#include "algo/distance.h"
#include "algo/vecops.h"
#include "core/memory.h"
#include "core/platform.h"
#include "index/posting_build.h"
#include "index/posting_convert.h"
#include "index/posting_page.h"
#include "index/posting_scan.h"
#include "index/query_scan.h"
#include "index/storage.h"
#include "quant/fastscan.h"
#include "quant/rabitq.h"
#include "standalone/api.h"
#include "standalone/index.h"
#include "standalone/parallel_scan.h"
#include "standalone/query.h"
#include "vs_test.h"

TEST_GROUP(Standalone);
TEST_MEMCTX_FIXTURE();

/* ----------------------------------------------------------------
 * Helpers
 * ---------------------------------------------------------------- */

/* Generate random float32 vectors (deterministic via seed) */
static float *
make_vectors(uint32_t nvecs, uint32_t dim, uint32_t seed)
{
	uint32_t rng  = seed;
	float	*data = vs_alloc((size_t)nvecs * dim * sizeof(float));
	for (uint32_t i = 0; i < nvecs * dim; i++)
		data[i] = (float)((int)(vs_test_rand(&rng) % 10000) - 5000) / 5000.0f;
	return data;
}

/* Convenience: build index from array */
static PrismIndex *
build_from_array(
		const float			   *vecs,
		uint32_t				nvecs,
		uint32_t				dim,
		const PrismIndexConfig *config)
{
	VsArraySource src;
	vs_array_source_init(&src, vecs, nvecs, dim);
	return prism_index_build(&src.base, config, NULL);
}

/* Brute-force nearest neighbor for ground truth */
static void
brute_force_knn(
		const float *vecs,
		uint32_t	 nvecs,
		uint32_t	 dim,
		const float *query,
		uint32_t	 k,
		uint32_t	*ids)
{
	/* Simple O(n*k) selection */
	float *dists = vs_alloc(nvecs * sizeof(float));
	for (uint32_t i = 0; i < nvecs; i++)
	{
		float d = 0;
		for (uint32_t j = 0; j < dim; j++)
		{
			float diff = vecs[(size_t)i * dim + j] - query[j];
			d += diff * diff;
		}
		dists[i] = d;
	}

	for (uint32_t i = 0; i < k; i++)
	{
		uint32_t best = 0;
		for (uint32_t j = 1; j < nvecs; j++)
			if (dists[j] < dists[best])
				best = j;
		ids[i]		= best;
		dists[best] = INFINITY;
	}
	vs_free(dists);
}

/* ----------------------------------------------------------------
 * PrismIndex tests
 * ---------------------------------------------------------------- */

TEST(index_build_basic)
{
	float *vecs = make_vectors(1000, 32, 42);

	PrismIndexConfig config = {
			.nlist		   = 10,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
	};

	PrismIndex *idx = build_from_array(vecs, 1000, 32, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");
	ASSERT_EQ(idx->base.dim, 32, "dim should match");
	ASSERT_EQ(idx->nvecs, 1000, "nvecs should match");
	ASSERT_TRUE(idx->nlist > 0, "should have clusters");
	ASSERT_TRUE(idx->base.nlevels > 0, "should have levels");

	prism_index_destroy(idx);
}

TEST(index_build_stats_fully_written)
{
	/* Callers read the stats struct whole -- api.c copies it into
	 * PrismBuildInfo and prism_build_stats_print reports every field -- but
	 * each build path writes only the phases it ran, and ms_refine has no
	 * standalone producer at all. The poison catches any field left over
	 * from the caller's stack. */
	float *vecs = make_vectors(500, 16, 7);

	PrismIndexConfig config = {
			.nlist		   = 8,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
	};

	PrismBuildStats stats;
	memset(&stats, 0xAB, sizeof(stats));

	VsArraySource src;
	vs_array_source_init(&src, vecs, 500, 16);
	PrismIndex *idx = prism_index_build(&src.base, &config, &stats);
	ASSERT_NOT_NULL(idx, "build should succeed");

	ASSERT_TRUE(stats.ms_refine == 0.0, "ms_refine is written");
	ASSERT_TRUE(stats.ms_total >= 0.0, "ms_total is written");
	ASSERT_TRUE(stats.total_pages != 0xABABABABu, "total_pages is written");
	ASSERT_TRUE(stats.merge_input != 0xABABABABu, "merge_input is written");
	ASSERT_TRUE(stats.merge_output != 0xABABABABu, "merge_output is written");

	prism_index_destroy(idx);
}

TEST(index_build_cosine)
{
	float *vecs = make_vectors(500, 16, 99);

	PrismIndexConfig config = {
			.nlist		   = 5,
			.metric		   = DISTANCE_COSINE,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
	};

	PrismIndex *idx = build_from_array(vecs, 500, 16, &config);
	ASSERT_NOT_NULL(idx, "cosine build should succeed");
	ASSERT_EQ(idx->base.metric, DISTANCE_COSINE, "metric should be cosine");

	prism_index_destroy(idx);
}

TEST(index_build_null_fails)
{
	PrismIndexConfig config = {.nlist = 10, .metric = DISTANCE_L2};

	ASSERT_NULL(
			prism_index_build(NULL, &config, NULL), "null src should fail");

	float		  dummy = 1.0f;
	VsArraySource src;

	vs_array_source_init(&src, &dummy, 0, 32);
	ASSERT_NULL(
			prism_index_build(&src.base, &config, NULL),
			"zero nvecs should fail");

	vs_array_source_init(&src, &dummy, 100, 0);
	ASSERT_NULL(
			prism_index_build(&src.base, &config, NULL),
			"zero dim should fail");

	vs_array_source_init(&src, &dummy, 100, 32);
	ASSERT_NULL(
			prism_index_build(&src.base, NULL, NULL),
			"null config should fail");

	/* Refused before anything is read, so the one float is enough. */
	vs_array_source_init(&src, &dummy, 100, 65568);
	ASSERT_NULL(
			prism_index_build(&src.base, &config, NULL),
			"a dimension past 16 bits should fail, not wrap");
}

TEST(index_build_float32_centroids)
{
	float *vecs = make_vectors(500, 16, 77);

	PrismIndexConfig config = {
			.nlist		  = 5,
			.metric		  = DISTANCE_L2,
			.centroid_fmt = PRISM_CENTROID_FMT_FLOAT,
	};

	PrismIndex *idx = build_from_array(vecs, 500, 16, &config);
	ASSERT_NOT_NULL(idx, "float32 centroid build should succeed");

	prism_index_destroy(idx);
}

/* ----------------------------------------------------------------
 * Auto nprobe
 * ---------------------------------------------------------------- */

TEST(auto_nprobe)
{
	/* Floor: small indexes probe at least 10 lists, but never more
	 * than the lists that exist. */
	ASSERT_EQ(prism_auto_nprobe(4), 4, "clamped to nlist");
	ASSERT_EQ(prism_auto_nprobe(10), 10, "floor at 10");
	ASSERT_EQ(prism_auto_nprobe(100), 10, "floor still binding at 100");

	/* Curve: ~0.5 * sqrt(nlist). */
	ASSERT_EQ(prism_auto_nprobe(40000), 100, "10M-scale auto nlist");
	ASSERT_EQ(prism_auto_nprobe(240000), 245, "50M-scale auto nlist");
	ASSERT_EQ(prism_auto_nprobe(400000), 317, "100M-scale auto nlist");

	/* Cap: past the measured range explicit settings take over. */
	ASSERT_EQ(prism_auto_nprobe(2000000000), 2048, "capped at 2048");
}

/* ----------------------------------------------------------------
 * PrismQueryCtx tests
 * ---------------------------------------------------------------- */

TEST(query_ctx_create_destroy)
{
	float *vecs = make_vectors(500, 16, 42);

	PrismIndexConfig config = {
			.nlist		   = 5,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
	};

	PrismIndex	  *idx	= build_from_array(vecs, 500, 16, &config);
	PrismQueryCtx *qctx = prism_query_ctx_create(idx, 10, 5);
	ASSERT_NOT_NULL(qctx, "query ctx should succeed");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

TEST(query_ctx_null_fails)
{
	ASSERT_NULL(prism_query_ctx_create(NULL, 10, 5), "null idx should fail");
}

TEST(query_exec_returns_results)
{
	uint32_t dim = 32, nvecs = 1000, k = 5, nprobe = 10;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = 10,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
	};

	PrismIndex	  *idx	= build_from_array(vecs, nvecs, dim, &config);
	PrismQueryCtx *qctx = prism_query_ctx_create(idx, k, nprobe);

	/* Query with the first vector — scan all clusters */
	uint32_t result_ids[5];
	uint32_t count = prism_query_exec(
			qctx,
			vecs,
			k,
			nprobe,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			result_ids);

	ASSERT_TRUE(count > 0, "should return results");
	ASSERT_TRUE(count <= k, "should not exceed k");

	/* All result IDs should be valid vector indices */
	for (uint32_t i = 0; i < count; i++)
		ASSERT_TRUE(result_ids[i] < nvecs, "result ID in range");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

TEST(query_exec_recall)
{
	uint32_t dim = 32, nvecs = 2000, k = 10;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = 20,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
	};

	PrismIndex	  *idx	= build_from_array(vecs, nvecs, dim, &config);
	PrismQueryCtx *qctx = prism_query_ctx_create(idx, k, 20);

	/* Run 10 queries and check average recall */
	uint32_t total_hits = 0;
	uint32_t nqueries	= 10;

	for (uint32_t q = 0; q < nqueries; q++)
	{
		const float *query = vecs + (size_t)(q * 100) * dim;

		uint32_t result_ids[10];
		uint32_t count = prism_query_exec(
				qctx,
				query,
				k,
				10,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				result_ids);

		/* Compute ground truth */
		uint32_t gt_ids[10];
		brute_force_knn(vecs, nvecs, dim, query, k, gt_ids);

		/* Count hits */
		for (uint32_t i = 0; i < count; i++)
			for (uint32_t g = 0; g < k; g++)
				if (result_ids[i] == gt_ids[g])
					total_hits++;
	}

	double recall = (double)total_hits / (nqueries * k);
	/* With nprobe=10 on 20 clusters, recall should be reasonable */
	ASSERT_TRUE(recall > 0.2, "recall should be > 0.2");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

/*
 * Verify each cluster head's stamped metadata against a ground-truth walk.
 * The build populates head->tail_blkno / head->live_count directly (no runtime
 * chain walk): the parallel leader builds each list from the cluster-sorted
 * entry stream and stamps the head as it writes — so the stamped tail must be
 * the real last block and the stamped live count the real entry count.
 */
/* Sums prism_posting_page_count over a chain; `state` is a uint32_t *. */
static bool
sum_page_count(PrismPostingChainPos *pos, void *state)
{
	*(uint32_t *)state += prism_posting_page_count(pos->page);
	return true;
}

typedef struct ChainTally
{
	uint32_t	count;
	BlockNumber tail; /* last page the walk saw */
} ChainTally;

static bool
tally_page(PrismPostingChainPos *pos, void *state)
{
	ChainTally *t = state;

	t->count += prism_posting_page_count(pos->page);
	t->tail = pos->blkno;
	return true;
}

static void
verify_head_meta(VsTestResult *result, PrismIndex *idx)
{
	VsStorage *st	  = idx->base.posting_storage;
	uint32_t   stride = prism_posting_reference_pages(
			  idx->base.dim, PRISM_POSTING_REFERENCE_FLOAT32);
	for (uint32_t c = 0; c < idx->nlist; c++)
	{
		BlockNumber head =
				prism_leaf_head_blkno(idx->first_posting, c, stride);
		if (head == InvalidBlockNumber)
			continue;

		ChainTally tally = {.tail = head};

		prism_posting_chain_walk(st, head, tally_page, &tally);

		BlockNumber tail  = tally.tail;
		uint32_t	count = tally.count;

		Page hp = vs_storage_read_page(st, head);
		ASSERT_EQ(
				count,
				prism_posting_head_live_count(hp),
				"stamped live_count must match the walked entry count");
		ASSERT_EQ(
				tail,
				prism_posting_head_tail(hp),
				"stamped tail_blkno must match the actual chain tail");
		vs_storage_release_page(st, head);
	}
}

typedef struct FormatTally
{
	Dimension dim;
	uint32_t  fastscan;
	uint32_t  aos;
} FormatTally;

static bool
tally_format(PrismPostingChainPos *pos, void *state)
{
	FormatTally					 *t	 = state;
	const PrismPostingPageOpaque *op = prism_posting_opaque(pos->page);

	if (prism_posting_is_reference_only_page(op->flags, t->dim))
		return true;
	if (op->flags & PRISM_POSTING_PAGE_FASTSCAN)
		t->fastscan++;
	else if (op->entry_count > 0)
		t->aos++;
	return true;
}

/* Entry pages of every list, by format. */
static FormatTally
tally_entry_formats(PrismIndex *idx)
{
	FormatTally t	   = {.dim = idx->base.dim};
	uint32_t	stride = prism_posting_reference_pages(
			   idx->base.dim, PRISM_POSTING_REFERENCE_FLOAT32);

	for (uint32_t c = 0; c < idx->nlist; c++)
		prism_posting_chain_walk(
				idx->base.posting_storage,
				prism_leaf_head_blkno(idx->first_posting, c, stride),
				tally_format,
				&t);
	return t;
}

/*
 * Paged + parallel build runs the shared do_parallel_build driver (the same
 * code path as the PG extension). Build, query, and check recall to confirm
 * the driver produces a correct, queryable index in the standalone back-end.
 */
TEST(query_exec_recall_pages_parallel)
{
	uint32_t dim = 32, nvecs = 2000, k = 10;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = 20,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 4, /* force the parallel driver */
	};

	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "paged parallel build should succeed");

	verify_head_meta(result, idx);

	PrismQueryCtx *qctx = prism_query_ctx_create(idx, k, 20);

	uint32_t total_hits = 0;
	uint32_t nqueries	= 10;
	for (uint32_t q = 0; q < nqueries; q++)
	{
		const float *query = vecs + (size_t)(q * 100) * dim;

		uint32_t result_ids[10];
		uint32_t count = prism_query_exec(
				qctx,
				query,
				k,
				20,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				result_ids);

		uint32_t gt_ids[10];
		brute_force_knn(vecs, nvecs, dim, query, k, gt_ids);

		for (uint32_t i = 0; i < count; i++)
			for (uint32_t g = 0; g < k; g++)
				if (result_ids[i] == gt_ids[g])
					total_hits++;
	}

	double recall = (double)total_hits / (nqueries * k);
	ASSERT_TRUE(recall > 0.2, "paged parallel recall should be > 0.2");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

TEST(query_exec_recall_pages_parallel_depth3)
{
	/* Depth-3 streamed tree through the driver (explicit fan_out; the auto
	 * sqrt fan_out never exceeds two levels at test scale): batched subtree
	 * ring across several batches, blob replay, formula heads. */
	uint32_t dim = 32, nvecs = 2000, k = 10;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = 40,
			.fan_out	   = 4,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 2,
	};

	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "paged parallel depth-3 build should succeed");

	verify_head_meta(result, idx);

	PrismQueryCtx *qctx = prism_query_ctx_create(idx, k, 40);

	uint32_t total_hits = 0;
	uint32_t nqueries	= 10;
	for (uint32_t q = 0; q < nqueries; q++)
	{
		const float *query = vecs + (size_t)(q * 100) * dim;

		uint32_t result_ids[10];
		uint32_t count = prism_query_exec(
				qctx,
				query,
				k,
				40,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				result_ids);

		uint32_t truth[10];
		brute_force_knn(vecs, nvecs, dim, query, k, truth);
		for (uint32_t i = 0; i < count; i++)
			for (uint32_t j = 0; j < k; j++)
				if (result_ids[i] == truth[j])
				{
					total_hits++;
					break;
				}
	}
	/* This asserts pipeline correctness, not search quality: a framing or
	 * replay bug streams a garbage subtree and collapses recall to near
	 * zero, while a healthy build lands in 0.84-0.91 (the parallel build is
	 * not bit-reproducible -- work-stealing scan order varies the k-means
	 * seeding -- so the exact value moves run to run). */
	double recall = (double)total_hits / (nqueries * k);
	ASSERT_TRUE(recall > 0.75, "depth-3 paged recall at full probe");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

/*
 * A spilled dimension end to end: the paged build (serial and parallel)
 * lays out reference chains and strided heads, and the paged query gathers
 * them. Self-retrieval rather than brute-force recall: uniform random data
 * at 4096 dimensions has no neighbors to speak of (every pair is nearly
 * equidistant), while a stored vector queried exactly is at distance zero
 * and must come back first. The in-RAM build addresses leaves by index
 * (stride 1) and must keep working too.
 */
static void
check_wide_dim_recall(
		VsTestResult *result, int nworkers, bool paged, int fastscan)
{
	uint32_t dim = 4096, nvecs = 600, k = 5, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = paged ? PRISM_POSTING_FMT_PAGES
								   : PRISM_POSTING_FMT_FLAT,
			.fastscan	   = fastscan,
			.nworkers	   = nworkers,
	};

	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build at 4096 should succeed");
	if (paged)
	{
		/* The reserved mean pages precede the centroid region. The serial
		 * writer emits the root after its children. */
		BlockNumber first = prism_first_centroid_blkno(dim);
		BlockNumber root  = idx->base.first_centroid;
		ASSERT_EQ(4u, first, "centroid region starts at block 4");
		ASSERT_TRUE(
				root >= first && root < idx->first_posting,
				"root is in the centroid region");
		if (nworkers == 0)
			ASSERT_TRUE(root > first, "serial root follows its children");
		else
			ASSERT_EQ(first, root, "parallel root comes first");
		verify_head_meta(result, idx);

		FormatTally formats = tally_entry_formats(idx);
		if (fastscan)
		{
			ASSERT_TRUE(formats.fastscan > 0, "the lists are fastscan");
			ASSERT_EQ(0u, formats.aos, "with no AoS entry page");
		}
		else
			ASSERT_EQ(0u, formats.fastscan, "the lists are AoS");
	}

	PrismQueryCtx *qctx	 = prism_query_ctx_create(idx, k, nlist);
	uint32_t	   found = 0, nqueries = 40;
	for (uint32_t q = 0; q < nqueries; q++)
	{
		uint32_t vid = q * 13;
		uint32_t result_ids[5];
		uint32_t count = prism_query_exec(
				qctx,
				vecs + (size_t)vid * dim,
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				result_ids);
		if (count >= 1 && result_ids[0] == vid)
			found++;
	}
	/* Every list is probed and the rerank is exact, so a stored vector is
	 * always its own nearest neighbour. */
	ASSERT_EQ(nqueries, found, "a stored vector retrieves itself at 4096");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

TEST(wide_dim_paged_serial)
{
	check_wide_dim_recall(result, 0, true, 0);
}

TEST(wide_dim_paged_parallel)
{
	check_wide_dim_recall(result, 4, true, 0);
}

TEST(wide_dim_in_ram)
{
	check_wide_dim_recall(result, 0, false, 0);
}

/* Fastscan lists start their stream after a spilled reference chain. */
TEST(wide_dim_fastscan_serial)
{
	check_wide_dim_recall(result, 0, true, 16);
}

TEST(wide_dim_fastscan_parallel)
{
	check_wide_dim_recall(result, 4, true, 16);
}

TEST(paged_serial_repeatable)
{
	const uint32_t	 dim = 32, nvecs = 1500;
	float			*vecs	= make_vectors(nvecs, dim, 17);
	PrismIndexConfig config = {
			.nlist		   = 16,
			.fan_out	   = 4,
			.metric		   = DISTANCE_COSINE,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.fastscan	   = 16,
			.nworkers	   = 0,
	};
	memset(vecs, 0, (size_t)dim * sizeof(float));

	PrismIndex *a = build_from_array(vecs, nvecs, dim, &config);
	PrismIndex *b = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(a, "first build");
	ASSERT_NOT_NULL(b, "second build");
	BlockNumber first = prism_first_centroid_blkno(dim);
	ASSERT_TRUE(a->base.first_centroid > first, "serial postorder layout");
	ASSERT_EQ(a->base.first_centroid, b->base.first_centroid, "same root");
	ASSERT_EQ(a->first_posting, b->first_posting, "same posting start");
	ASSERT_EQ(
			a->posting_storage.next_blkno,
			b->posting_storage.next_blkno,
			"same size");
	verify_head_meta(result, a);
	verify_head_meta(result, b);

	PrismQueryCtx *qa = prism_query_ctx_create(a, 5, 3);
	PrismQueryCtx *qb = prism_query_ctx_create(b, 5, 3);
	for (uint32_t i = 1; i <= 10; i++)
	{
		uint32_t	 ids_a[5], ids_b[5];
		const float *query = vecs + (size_t)i * dim;
		uint32_t	 na	   = prism_query_exec(
				   qa, query, 5, 3, VS_DISTANCE_MODE_ASYMMETRIC, true, ids_a);
		uint32_t nb = prism_query_exec(
				qb, query, 5, 3, VS_DISTANCE_MODE_ASYMMETRIC, true, ids_b);
		ASSERT_EQ(5u, na, "first build supplies full top k");
		ASSERT_EQ(na, nb, "same result count");
		ASSERT_MEM_EQ(ids_a, ids_b, sizeof(ids_a), "same ranking");
		for (uint32_t j = 0; j < na; j++)
			ASSERT_TRUE(ids_a[j] != 0, "zero vector is not a cosine result");
	}
	prism_query_ctx_destroy(qa);
	prism_query_ctx_destroy(qb);
	prism_index_destroy(a);
	prism_index_destroy(b);
}

/*
 * A query that outgrows the candidate buffer leaves the context usable:
 * later queries answer as a fresh context does.
 */
TEST(paged_query_state_survives_buffer_growth)
{
	const uint32_t	 dim = 32, nvecs = 1500, ndup = 300, nprobe = 16;
	float			*vecs	= make_vectors(nvecs, dim, 29);
	PrismIndexConfig config = {
			.nlist		   = nprobe,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 0,
	};

	/* Rows the estimates cannot tell apart all stay candidates. */
	for (uint32_t i = 1; i < ndup; i++)
		memcpy(vecs + (size_t)i * dim, vecs, (size_t)dim * sizeof(float));

	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build");

	PrismQueryCtx *reused = prism_query_ctx_create(idx, 1, nprobe);
	const uint32_t rows[] = {ndup + 7, 0, ndup + 7, ndup + 300, 0, 1400};

	for (size_t q = 0; q < sizeof(rows) / sizeof(rows[0]); q++)
	{
		const float	  *query	 = vecs + (size_t)rows[q] * dim;
		PrismQueryCtx *fresh	 = prism_query_ctx_create(idx, 1, nprobe);
		uint32_t	   id_reused = UINT32_MAX, id_fresh = UINT32_MAX;

		uint32_t n_reused = prism_query_exec(
				reused,
				query,
				1,
				nprobe,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				&id_reused);
		uint32_t n_fresh = prism_query_exec(
				fresh,
				query,
				1,
				nprobe,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				&id_fresh);

		ASSERT_EQ(1u, n_reused, "one result");
		ASSERT_EQ(n_fresh, n_reused, "same result count");
		ASSERT_EQ(id_fresh, id_reused, "same nearest row");
		prism_query_ctx_destroy(fresh);
	}

	prism_query_ctx_destroy(reused);
	prism_index_destroy(idx);
}

/* Bytes allocated in a context and in everything below it. */
static size_t
memctx_tree_allocated(VsMemCtx ctx)
{
	size_t total = vs_memctx_total_allocated(ctx);

	for (VsMemCtx child = ctx->first_child; child != NULL;
		 child			= child->next_sibling)
		 total += memctx_tree_allocated(child);
	return total;
}

/* A query context holds no more after a repeated query than before it. */
TEST(paged_query_retains_no_memory)
{
	const uint32_t	 dim = 32, nvecs = 1500, nprobe = 16, k = 10;
	float			*vecs	= make_vectors(nvecs, dim, 31);
	PrismIndexConfig config = {
			.nlist		   = nprobe,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 0,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build");

	VsMemCtx	   owner  = vs_memctx_create(NULL, "query owner");
	VsMemCtx	   caller = vs_memctx_switch(owner);
	PrismQueryCtx *ctx	  = prism_query_ctx_create(idx, k, nprobe);
	vs_memctx_switch(caller);
	ASSERT_NOT_NULL(ctx, "query context");

	uint32_t ids[10];
	size_t	 warm = 0;

	for (int q = 0; q < 20; q++)
	{
		uint32_t n = prism_query_exec(
				ctx, vecs, k, nprobe, VS_DISTANCE_MODE_ASYMMETRIC, true, ids);
		ASSERT_EQ(k, n, "k results");

		if (q == 2)
			warm = memctx_tree_allocated(owner);
		else if (q > 2)
			ASSERT_EQ(
					warm,
					memctx_tree_allocated(owner),
					"no growth after warm-up");
	}
	ASSERT_TRUE(warm > 0, "the owner sees the query context");

	prism_query_ctx_destroy(ctx);
	vs_memctx_delete(owner);
	prism_index_destroy(idx);
}

TEST(paged_rejects_invalid_fan_out)
{
	float			*vecs	= make_vectors(64, 16, 11);
	PrismIndexConfig config = {
			.nlist		   = 12,
			.fan_out	   = 1,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 1,
	};
	ASSERT_NULL(
			build_from_array(vecs, 64, 16, &config),
			"reject fan_out 1 before starting a worker");
	config.fan_out = PRISM_MAX_FAN_OUT + 1;
	ASSERT_NULL(
			build_from_array(vecs, 64, 16, &config),
			"parallel build rejects an out-of-range fan-out");
	config.nworkers = 0;
	ASSERT_NULL(
			build_from_array(vecs, 64, 16, &config),
			"serial build rejects an out-of-range fan-out");
}

TEST(paged_serial_samples_nonzero_cosine_vectors)
{
	/* At this dimension the sample cap is 2048 rows. Place every
	 * nonzero vector where striding over all 2064 rows would miss it. */
	const uint32_t dim = 8192, nvecs = 2064;
	float		  *vecs = vs_alloc0((size_t)nvecs * dim * sizeof(float));
	for (uint32_t i = 0; i < 16; i++)
	{
		uint32_t id					   = 129 * (i + 1) - 1;
		vecs[(size_t)id * dim + i % 2] = 1.0f;
	}
	PrismIndexConfig config = {
			.nlist		   = 2,
			.fan_out	   = 2,
			.metric		   = DISTANCE_COSINE,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 0,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "sparse cosine input builds");
	ASSERT_EQ(2u, idx->nlist, "training sees the nonzero vectors");
	prism_index_destroy(idx);
}

/*
 * The buffer a query state keeps for spilled references grows geometrically.
 * The arena frees nothing until the state goes, so growing it to exactly each
 * larger probe set would keep every smaller buffer from earlier queries alive.
 * Raising nprobe one step at a time asks for a slightly larger buffer on
 * every query, which is the case that would pile them up.
 */
TEST(tie_collection_needs_the_rerank)
{
	/* Identical vectors score identically with no error, so every one
	 * after the k-th arrives level with the threshold. keep_ties
	 * decides whether they are buffered.
	 *
	 * Without the rerank there is nothing to separate a real tie from
	 * two estimates that happen to meet, so the result is cut to k
	 * either way and the run must not be collected. Asserting the
	 * buffer rather than the result count is the point: the result is
	 * k whether or not the gate works. */
	uint32_t dim = 8, nvecs = 512, nlist = 4, k = 10;
	float	*vecs = vs_alloc((size_t)nvecs * dim * sizeof(float));

	memset(vecs, 0, (size_t)nvecs * dim * sizeof(float));

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	float			query[8] = {0};
	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	/* Ties wanted and the rerank available: the run is collected. */
	prism_query_execute(
			&qs,
			query,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			true,
			NULL);
	uint32_t with_rerank = qs.topk.cand_count;

	/* Ties wanted but no rerank: nothing above can use them. */
	prism_query_execute(
			&qs,
			query,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			false,
			true,
			NULL);
	uint32_t without_rerank = qs.topk.cand_count;

	ASSERT_TRUE(with_rerank > k, "the tied run is collected for a rerank");
	ASSERT_TRUE(without_rerank <= k, "no rerank, so no run is buffered");

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

TEST(spilled_probe_buffer_grows_geometrically)
{
	uint32_t dim = 2048, nvecs = 320, nlist = 64, k = 5;
	float	*vecs = make_vectors(nvecs, dim, 7);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build at 2048 should succeed");

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);
	size_t before = vs_memctx_total_allocated(qs.memctx);

	for (uint32_t nprobe = 1; nprobe <= nlist / 2; nprobe++)
		prism_query_execute(
				&qs,
				vecs,
				k,
				nprobe,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				NULL);

	ASSERT_TRUE(qs.probe_refs_cap > 0, "the probe set was expanded");
	size_t buffer = (size_t)qs.probe_refs_cap *
					((size_t)dim * sizeof(float) + sizeof(BlockNumber));
	size_t grown = vs_memctx_total_allocated(qs.memctx) - before;
	ASSERT_TRUE(
			grown <= 3 * buffer,
			"growth stays within a small multiple of the final buffer");

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
}

/* Pulling a query row by row gives the rows of the query run at once. */
TEST(query_rows_pulled_match_execute)
{
	uint32_t dim = 32, nvecs = 600, k = 10, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	for (uint32_t vid = 0; vid < nvecs; vid += 97)
	{
		const float *query = vecs + (size_t)vid * dim;
		uint64_t	 expected_ids[10];
		Distance	 expected_dists[10];

		/* The result arrays are read here without the iterator. */
		uint32_t nexpected = prism_query_execute(
				&qs,
				query,
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				NULL);
		ASSERT_EQ(k, nexpected, "k rows come back");
		for (uint32_t i = 0; i < k; i++)
		{
			expected_ids[i]	  = qs.candidates[qs.result_order[i]].id;
			expected_dists[i] = qs.result_dists[i];
		}

		prism_query_begin(
				&qs,
				query,
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				NULL);

		PrismQueryRow row;
		uint32_t	  npulled = 0;

		while (prism_query_next(&qs, &row))
		{
			ASSERT_TRUE(npulled < k, "no more than k rows come");
			ASSERT_TRUE(
					expected_ids[npulled] == row.id,
					"the same row in the same place");
			ASSERT_TRUE(
					expected_dists[npulled] == row.distance,
					"at the same distance");
			npulled++;
		}
		ASSERT_EQ(k, npulled, "k rows are pulled");
		ASSERT_FALSE(prism_query_next(&qs, &row), "the query stays finished");

		prism_query_end(&qs);
		ASSERT_FALSE(prism_query_next(&qs, &row), "no rows after the end");
	}

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/*
 * Starting a query searches nothing. The search runs on the first pull,
 * and the query is its own copy by then.
 */
TEST(query_begin_searches_nothing_until_the_first_pull)
{
	uint32_t dim = 32, nvecs = 600, k = 10, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	float *query = vs_alloc(dim * sizeof(float));
	memcpy(query, vecs + (size_t)97 * dim, dim * sizeof(float));

	PrismQueryStats stats = {0};
	uint32_t		nwant = prism_query_execute(
			   &qs,
			   query,
			   k,
			   nlist,
			   VS_DISTANCE_MODE_ASYMMETRIC,
			   true,
			   false,
			   NULL);
	uint64_t want_ids[10];

	for (uint32_t i = 0; i < nwant; i++)
		want_ids[i] = qs.candidates[qs.result_order[i]].id;

	prism_query_begin(
			&qs,
			query,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			&stats);
	ASSERT_EQ(0, stats.clusters_scanned, "no list is read at begin");
	ASSERT_EQ(0, stats.centroid_ns, "no routing is timed at begin");

	/* The caller's vector can be reused before the first pull. */
	memset(query, 0, dim * sizeof(float));

	PrismQueryRow row;
	uint32_t	  n = 0;

	ASSERT_TRUE(prism_query_next(&qs, &row), "the first pull finds a row");
	ASSERT_TRUE(stats.clusters_scanned > 0, "the first pull reads lists");
	ASSERT_TRUE(stats.centroid_ns > 0, "and times the routing");
	do
	{
		ASSERT_TRUE(n < nwant, "no more rows than a whole run gives");
		ASSERT_TRUE(want_ids[n] == row.id, "the rows of the whole run");
		n++;
	} while (prism_query_next(&qs, &row));
	ASSERT_EQ(nwant, n, "every row comes");

	prism_query_end(&qs);
	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(query);
	vs_free(vecs);
}

/*
 * A query ended before its first pull never searches, and the state is
 * ready for the next query.
 */
TEST(query_ended_before_the_first_pull_then_reused)
{
	uint32_t dim = 32, nvecs = 600, k = 10, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	const float *query = vecs + (size_t)97 * dim;
	uint32_t	 nwant = prism_query_execute(
			&qs,
			query,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			NULL);
	uint64_t want_ids[10];

	for (uint32_t i = 0; i < nwant; i++)
		want_ids[i] = qs.candidates[qs.result_order[i]].id;

	PrismQueryStats stats = {0};
	PrismQueryRow	row;

	prism_query_begin(
			&qs,
			query,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			&stats);
	prism_query_end(&qs);
	ASSERT_FALSE(prism_query_next(&qs, &row), "an ended query gives no rows");
	ASSERT_EQ(0, stats.clusters_scanned, "and reads no list");
	ASSERT_EQ(0, stats.centroid_ns, "and times no routing");

	/* The state serves the next query as if nothing had happened. */
	memset(&stats, 0, sizeof(stats));
	prism_query_begin(
			&qs,
			query,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			&stats);

	uint32_t n = 0;

	while (prism_query_next(&qs, &row))
	{
		ASSERT_TRUE(n < nwant, "no more rows than a whole run gives");
		ASSERT_TRUE(want_ids[n] == row.id, "the rows of the whole run");
		n++;
	}
	ASSERT_EQ(nwant, n, "every row comes");
	ASSERT_TRUE(stats.clusters_scanned > 0, "the new query reads lists");

	prism_query_end(&qs);
	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/* Ending a query early leaves nothing behind for the next one. */
TEST(query_ended_early_then_reused)
{
	uint32_t dim = 32, nvecs = 600, k = 10, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryCtx *qctx	  = prism_query_ctx_create(idx, k, nlist);
	const float	  *first  = vecs;
	const float	  *second = vecs + (size_t)300 * dim;
	uint32_t	   id;

	prism_query_ctx_begin(
			qctx, first, k, nlist, VS_DISTANCE_MODE_ASYMMETRIC, true);
	ASSERT_TRUE(prism_query_ctx_next(qctx, &id), "a first row comes");
	prism_query_ctx_end(qctx);
	ASSERT_FALSE(
			prism_query_ctx_next(qctx, &id),
			"the rows not yet pulled are gone");

	uint32_t expected[10];
	prism_query_exec(
			qctx,
			second,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			expected);

	prism_query_ctx_begin(
			qctx, second, k, nlist, VS_DISTANCE_MODE_ASYMMETRIC, true);
	for (uint32_t i = 0; i < k; i++)
	{
		ASSERT_TRUE(prism_query_ctx_next(qctx, &id), "a row comes");
		ASSERT_EQ(expected[i], id, "it belongs to the second query");
	}
	prism_query_ctx_end(qctx);

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/* An index that is not paged cannot be pulled from row by row. */
TEST(query_begin_refuses_flat_index)
{
	uint32_t dim = 32, nvecs = 600, k = 5, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_FLAT,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryCtx *qctx = prism_query_ctx_create(idx, k, nlist);

	ASSERT_FALSE(prism_query_ctx_pullable(qctx), "it says so up front");
	ASSERT_FALSE(
			prism_query_ctx_begin(
					qctx, vecs, k, nlist, VS_DISTANCE_MODE_ASYMMETRIC, true),
			"begin says no");
	/* A caller can end the query all the same. */
	prism_query_ctx_end(qctx);

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/*
 * A cosine query finds the same rows at any magnitude, also in an index
 * that is not paged.
 */
TEST(scaled_cosine_query_flat)
{
	uint32_t dim = 32, nvecs = 600, k = 5, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_COSINE,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_FLAT,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryCtx *qctx		= prism_query_ctx_create(idx, k, nlist);
	const float	   scales[] = {1e25f, 1e-25f};
	float		  *query	= vs_alloc(dim * sizeof(float));

	for (uint32_t vid = 0; vid < nvecs; vid += 97)
	{
		const float *stored = vecs + (size_t)vid * dim;
		uint32_t	 expected[5];
		uint32_t	 nexpected = prism_query_exec(
				qctx,
				stored,
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				expected);
		ASSERT_EQ(k, nexpected, "k rows come back");

		for (size_t s = 0; s < sizeof(scales) / sizeof(scales[0]); s++)
		{
			uint32_t result_ids[5];

			for (uint32_t d = 0; d < dim; d++)
				query[d] = stored[d] * scales[s];

			uint32_t count = prism_query_exec(
					qctx,
					query,
					k,
					nlist,
					VS_DISTANCE_MODE_ASYMMETRIC,
					true,
					result_ids);
			ASSERT_EQ(nexpected, count, "as many rows at any scale");
			for (uint32_t i = 0; i < count; i++)
				ASSERT_EQ(expected[i], result_ids[i], "and the same rows");
		}
	}

	vs_free(query);
	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

/*
 * A NULL query has no distance to any row, and neither has a zero query
 * under cosine. Under every metric and on both entry page formats, k
 * distinct stored rows come back for them, each at a NaN distance.
 */
static void
check_null_and_zero_query(
		VsTestResult *result, DistanceMetric metric, int fastscan)
{
	uint32_t dim = 32, nvecs = 600, k = 5, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = metric,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.fastscan	   = fastscan,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	FormatTally formats = tally_entry_formats(idx);
	if (fastscan)
		ASSERT_EQ(0u, formats.aos, "the lists are fastscan");
	else
		ASSERT_EQ(0u, formats.fastscan, "the lists are AoS");

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);
	if (fastscan)
		prism_posting_scan_enable_fastscan(&qs.pscan, fastscan);

	float		*zero_query = vs_alloc0(dim * sizeof(float));
	const float *queries[]	= {NULL, zero_query, vecs};

	for (uint32_t q = 0; q < 3; q++)
	{
		prism_query_execute(
				&qs,
				queries[q],
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				NULL);
		ASSERT_EQ(k, qs.nresults, "k rows come back");

		bool undefined = queries[q] == NULL || (queries[q] == zero_query &&
												metric == DISTANCE_COSINE);

		for (uint32_t i = 0; i < qs.nresults; i++)
		{
			uint64_t id = qs.candidates[qs.result_order[i]].id;

			ASSERT_TRUE(
					prism_posting_decode_vector_id(id) < nvecs,
					"each row is a stored one");
			if (undefined)
				ASSERT_TRUE(isnan(qs.result_dists[i]), "with no distance");
			else
				ASSERT_TRUE(
						isfinite(qs.result_dists[i]),
						"with a finite distance");
			for (uint32_t j = 0; j < i; j++)
				ASSERT_TRUE(
						id != qs.candidates[qs.result_order[j]].id,
						"and is returned once");
		}
	}

	vs_free(zero_query);
	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

TEST(null_and_zero_query_l2_aos)
{
	check_null_and_zero_query(result, DISTANCE_L2, 0);
}

TEST(null_and_zero_query_l2_fastscan)
{
	check_null_and_zero_query(result, DISTANCE_L2, 16);
}

TEST(null_and_zero_query_inner_product_aos)
{
	check_null_and_zero_query(result, DISTANCE_INNER_PRODUCT, 0);
}

TEST(null_and_zero_query_inner_product_fastscan)
{
	check_null_and_zero_query(result, DISTANCE_INNER_PRODUCT, 16);
}

TEST(null_and_zero_query_cosine_aos)
{
	check_null_and_zero_query(result, DISTANCE_COSINE, 0);
}

TEST(null_and_zero_query_cosine_fastscan)
{
	check_null_and_zero_query(result, DISTANCE_COSINE, 16);
}

/* A query's statistics count the lists it scanned and what it read from
 * them, and start again with each query. */
TEST(query_stats_count_one_query)
{
	uint32_t dim = 32, nvecs = 600, k = 5, nlist = 6;
	float	*vecs = make_vectors(nvecs, dim, 42);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	/* The build may make more lists than it was asked for. */
	nlist = idx->base.nlist;

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	for (uint32_t q = 0; q < 2; q++)
	{
		PrismQueryStats stats = {0};

		prism_query_execute(
				&qs,
				vecs + (size_t)q * dim,
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				&stats);
		ASSERT_EQ(nlist, stats.clusters_scanned, "every list is scanned");
		ASSERT_EQ(
				nvecs, stats.posting_entries_scanned, "and every vector once");
		ASSERT_TRUE(
				stats.posting_pages_read >= nlist,
				"from at least a page per list");
		ASSERT_EQ(0u, stats.posting_pages_skipped, "none of them skipped");
		ASSERT_TRUE(
				stats.max_contrib_rank < nlist,
				"results come from a scanned list");
	}

	PrismQueryStats stats = {0};

	prism_query_execute(
			&qs, vecs, k, 2, VS_DISTANCE_MODE_ASYMMETRIC, true, false, &stats);
	ASSERT_EQ(2u, stats.clusters_scanned, "a narrower probe scans fewer");
	ASSERT_TRUE(
			stats.posting_entries_scanned < nvecs,
			"and reads only their vectors");

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/* Vectors in tight, well separated groups, group g holding the rows
 * [g * per_group, (g + 1) * per_group). */
static float *
make_grouped_vectors(
		uint32_t ngroups, uint32_t per_group, uint32_t dim, uint32_t seed)
{
	uint32_t rng	= seed;
	float	*center = vs_alloc(dim * sizeof(float));
	float *data = vs_alloc((size_t)ngroups * per_group * dim * sizeof(float));

	for (uint32_t g = 0; g < ngroups; g++)
	{
		for (uint32_t j = 0; j < dim; j++)
			center[j] = (float)((int)(vs_test_rand(&rng) % 10000) - 5000) /
						500.0f;
		for (uint32_t m = 0; m < per_group; m++)
		{
			float *v = data + ((size_t)g * per_group + m) * dim;

			for (uint32_t j = 0; j < dim; j++)
				v[j] = center[j] +
					   (float)((int)(vs_test_rand(&rng) % 1000) - 500) /
							   5000.0f;
		}
	}
	vs_free(center);
	return data;
}

/*
 * With adaptive probing a scan stops once lists stop improving the top-k.
 * A query whose neighbours all sit in one tight group has them after the
 * first few lists, so it stops well short of nprobe with the same rows.
 */
TEST(adaptive_probing_stops_early)
{
	uint32_t dim = 32, ngroups = 100, per_group = 20, k = 5;
	uint32_t nvecs = ngroups * per_group;
	float	*vecs  = make_grouped_vectors(ngroups, per_group, dim, 11);

	PrismIndexConfig config = {
			.nlist		   = ngroups,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	uint32_t nlist = idx->base.nlist;

	PrismQueryState full, adaptive;
	prism_query_state_init(&full, &idx->base, k, nlist);
	prism_query_state_init(&adaptive, &idx->base, k, nlist);

	for (uint32_t q = 0; q < 10; q++)
	{
		const float	   *query	   = vecs + (size_t)(q * 191) * dim;
		PrismQueryStats full_stats = {0}, stats = {0};

		uint32_t n = prism_query_execute(
				&full,
				query,
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				&full_stats);
		ASSERT_EQ(nlist, full_stats.clusters_scanned, "a full probe");
		ASSERT_FALSE(full_stats.adaptive_probing, "reports it was not on");
		ASSERT_FALSE(full_stats.stopped_early, "and did not stop early");

		prism_query_set_adaptive_probing(true);
		uint32_t m = prism_query_execute(
				&adaptive,
				query,
				k,
				nlist,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				&stats);
		prism_query_set_adaptive_probing(false);

		ASSERT_TRUE(stats.adaptive_probing, "an adaptive probe reports it");
		ASSERT_TRUE(stats.stopped_early, "stops early");
		ASSERT_TRUE(
				stats.clusters_scanned < nlist / 2,
				"well short of the lists it may scan");
		ASSERT_EQ(n, m, "with as many rows");
		for (uint32_t i = 0; i < n; i++)
			ASSERT_EQ(
					full.candidates[full.result_order[i]].id,
					adaptive.candidates[adaptive.result_order[i]].id,
					"and the same ones");
	}

	prism_query_state_cleanup(&adaptive);
	prism_query_state_cleanup(&full);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/*
 * Patience sets how long a scan waits past the last list that improved the
 * top-k. Vectors without groups improve it at any depth, so the wait is a
 * multiple of that depth and not the fewest lists a scan lets pass.
 */
TEST(adaptive_probing_patience_extends_the_scan)
{
	uint32_t dim = 32, nvecs = 4000, k = 5, nqueries = 20;
	float	*vecs = make_vectors(nvecs, dim, 5);

	PrismIndexConfig config = {
			.nlist		   = 200,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	uint32_t nlist = idx->base.nlist;

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	static const double patience[] = {0.0, 2.0, 8.0};
	uint32_t			scanned[3] = {0};

	prism_query_set_adaptive_probing(true);
	for (uint32_t p = 0; p < 3; p++)
	{
		prism_query_set_adaptive_probing_patience(patience[p]);
		for (uint32_t q = 0; q < nqueries; q++)
		{
			PrismQueryStats stats = {0};

			prism_query_execute(
					&qs,
					vecs + (size_t)(q * 97) * dim,
					k,
					nlist,
					VS_DISTANCE_MODE_ASYMMETRIC,
					true,
					false,
					&stats);
			scanned[p] += stats.clusters_scanned;
		}
	}
	prism_query_set_adaptive_probing_patience(8.0);
	prism_query_set_adaptive_probing(false);

	ASSERT_TRUE(scanned[0] < scanned[1], "patience 2 scans past patience 0");
	ASSERT_TRUE(scanned[1] < scanned[2], "and patience 8 further");
	ASSERT_TRUE(
			scanned[2] < nqueries * nlist,
			"while still stopping short of every list");

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/*
 * An adaptive scan stops on the probe order, so it puts compressed
 * centroids in exact order even when nprobe covers every list and there is
 * nothing extra to choose among.
 */
TEST(adaptive_probing_orders_a_full_probe)
{
	uint32_t dim = 32, nvecs = 4000, k = 5;
	float	*vecs = make_vectors(nvecs, dim, 5);

	PrismIndexConfig config = {
			.nlist		   = 200,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	uint32_t nlist = idx->base.nlist;

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);
	for (uint32_t i = 0; i < nlist; i++)
		qs.probe_order[i] = UINT32_MAX;

	prism_query_set_adaptive_probing(true);
	prism_query_execute(
			&qs,
			vecs,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			NULL);
	prism_query_set_adaptive_probing(false);

	bool *seen = vs_alloc0(nlist * sizeof(bool));

	for (uint32_t r = 0; r < nlist; r++)
	{
		uint32_t j = qs.probe_order[r];

		ASSERT_TRUE(j < nlist && !seen[j], "each list has one place");
		seen[j] = true;
		if (r > 0)
			ASSERT_TRUE(
					qs.probe_dists[qs.probe_order[r - 1]] <= qs.probe_dists[j],
					"in order of exact centroid distance");
	}

	vs_free(seen);
	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/* No list improves a top-k that is not full yet, and those lists must not
 * count towards stopping, or a large k would come back short. */
TEST(adaptive_probing_fills_the_top_k)
{
	uint32_t dim = 32, ngroups = 100, per_group = 20, k = 1000;
	uint32_t nvecs = ngroups * per_group;
	float	*vecs  = make_grouped_vectors(ngroups, per_group, dim, 11);

	PrismIndexConfig config = {
			.nlist		   = ngroups,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	uint32_t nlist = idx->base.nlist;

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	PrismQueryStats stats = {0};

	prism_query_set_adaptive_probing(true);
	uint32_t n = prism_query_execute(
			&qs,
			vecs,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			&stats);
	prism_query_set_adaptive_probing(false);

	ASSERT_EQ(k, n, "k rows come back");
	ASSERT_TRUE(
			stats.clusters_scanned > 16,
			"from more lists than the fewest a scan waits for");

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/* The runs a scan asked its posting storage to read ahead. */
#define READ_AHEAD_LOG_CAP 256

static BlockNumber g_read_ahead_runs[READ_AHEAD_LOG_CAP];
static uint32_t	   g_read_ahead_lens[READ_AHEAD_LOG_CAP];
static uint32_t	   g_read_ahead_nruns;

static void
log_prefetch_range(VsStorage *self, BlockNumber blkno, uint32_t nblocks)
{
	(void)self;
	if (g_read_ahead_nruns < READ_AHEAD_LOG_CAP)
	{
		g_read_ahead_runs[g_read_ahead_nruns]	= blkno;
		g_read_ahead_lens[g_read_ahead_nruns++] = nblocks;
	}
}

/*
 * A scan asks the storage to read ahead the pages that follow each list's
 * head: one run per list, in the order the lists are scanned, starting on
 * the page the head links to.
 */
TEST(scan_reads_ahead_list_continuations)
{
	uint32_t dim = 256, nvecs = 8000, nlist = 20, k = 5, nprobe = 8;
	float	*vecs = make_vectors(nvecs, dim, 3);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryState plain, logged;
	prism_query_state_init(&plain, &idx->base, k, idx->base.nlist);
	prism_query_state_init(&logged, &idx->base, k, idx->base.nlist);

	uint32_t n = prism_query_execute(
			&plain,
			vecs,
			k,
			nprobe,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			NULL);

	VsStorage		   *storage = idx->base.posting_storage;
	const VsStorageOps *inner	= storage->ops;
	VsStorageOps		ops		= *inner;

	g_read_ahead_nruns = 0;
	ops.prefetch_range = log_prefetch_range;
	storage->ops	   = &ops;

	PrismQueryStats stats = {0};
	uint32_t		m	  = prism_query_execute(
			   &logged,
			   vecs,
			   k,
			   nprobe,
			   VS_DISTANCE_MODE_ASYMMETRIC,
			   true,
			   false,
			   &stats);

	storage->ops = inner;

	ASSERT_EQ(nprobe, stats.clusters_scanned, "nprobe lists are scanned");
	ASSERT_TRUE(
			stats.posting_pages_read > nprobe,
			"and they run past their heads");
	ASSERT_EQ(nprobe, g_read_ahead_nruns, "a run is read ahead for each");

	for (uint32_t r = 0; r < g_read_ahead_nruns; r++)
	{
		uint32_t	j	 = logged.probe_order[r];
		BlockNumber head = logged.beam_results[j].posting_head;
		Page		page = vs_storage_read_page(storage, head);
		BlockNumber next = prism_posting_opaque(page)->next_blkno;

		vs_storage_release_page(storage, head);
		ASSERT_TRUE(next != InvalidBlockNumber, "a head links to a page");
		ASSERT_EQ(next, g_read_ahead_runs[r], "which is where its run starts");
		ASSERT_TRUE(g_read_ahead_lens[r] > 0, "and the run has pages");
	}

	ASSERT_EQ(n, m, "the rows are the same");
	for (uint32_t i = 0; i < n; i++)
		ASSERT_EQ(
				plain.candidates[plain.result_order[i]].id,
				logged.candidates[logged.result_order[i]].id,
				"in the same order");

	prism_query_state_cleanup(&logged);
	prism_query_state_cleanup(&plain);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/* Pages a posting list has after its head. */
static uint32_t
continuation_pages(VsStorage *storage, BlockNumber head)
{
	uint32_t	pages = 0;
	BlockNumber blkno = head;

	for (;;)
	{
		Page		page = vs_storage_read_page(storage, blkno);
		BlockNumber next = prism_posting_opaque(page)->next_blkno;

		vs_storage_release_page(storage, blkno);
		if (next == InvalidBlockNumber)
			return pages;
		blkno = next;
		pages++;
	}
}

/*
 * Read-ahead keeps a window of 64 lists ahead of the scan. The window is
 * filled before the first list is scanned, with runs of the starting
 * length. Each list scanned after that lets one more run in, sized from
 * the lists scanned so far.
 */
TEST(scan_reads_ahead_a_rolling_window)
{
	uint32_t dim = 128, nvecs = 36000, nlist = 120, k = 5, nprobe = 96;
	uint32_t window = 64, first_len = 8;
	float	*vecs = make_vectors(nvecs, dim, 5);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, idx->base.nlist);

	VsStorage		   *storage = idx->base.posting_storage;
	const VsStorageOps *inner	= storage->ops;
	VsStorageOps		ops		= *inner;

	g_read_ahead_nruns = 0;
	ops.prefetch_range = log_prefetch_range;
	storage->ops	   = &ops;

	PrismQueryStats stats = {0};

	prism_query_execute(
			&qs,
			vecs,
			k,
			nprobe,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			&stats);
	storage->ops = inner;

	ASSERT_EQ(nprobe, stats.clusters_scanned, "nprobe lists are scanned");
	ASSERT_TRUE(nprobe > window, "more than one window of them");
	ASSERT_EQ(nprobe, g_read_ahead_nruns, "a run is read ahead for each");

	uint32_t longest = 0;

	for (uint32_t r = 0; r < nprobe; r++)
	{
		uint32_t	j	  = qs.probe_order[r];
		BlockNumber head  = qs.beam_results[j].posting_head;
		uint32_t	pages = continuation_pages(storage, head);

		if (pages > longest)
			longest = pages;
	}
	ASSERT_TRUE(longest > 0, "lists run past their heads");
	ASSERT_TRUE(
			longest + longest / 4 + 1 < first_len,
			"and are shorter than the starting run");

	for (uint32_t r = 0; r < nprobe; r++)
	{
		if (r < window)
			ASSERT_EQ(
					first_len,
					g_read_ahead_lens[r],
					"the first window has the starting length");
		else
			ASSERT_TRUE(
					g_read_ahead_lens[r] <= longest + longest / 4 + 1,
					"later runs follow the lists scanned");
	}

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/* An adaptive scan reads ahead only the lists it is sure to reach, so one
 * that stops early has asked for no more runs than it scanned lists. */
TEST(adaptive_scan_reads_ahead_no_further_than_it_scans)
{
	uint32_t dim = 256, ngroups = 40, per_group = 400, k = 5;
	uint32_t nvecs = ngroups * per_group;
	float	*vecs  = make_grouped_vectors(ngroups, per_group, dim, 11);

	PrismIndexConfig config = {
			.nlist		   = ngroups,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	uint32_t nlist = idx->base.nlist;

	PrismQueryState qs;
	prism_query_state_init(&qs, &idx->base, k, nlist);

	VsStorage		   *storage = idx->base.posting_storage;
	const VsStorageOps *inner	= storage->ops;
	VsStorageOps		ops		= *inner;

	g_read_ahead_nruns = 0;
	ops.prefetch_range = log_prefetch_range;
	storage->ops	   = &ops;

	PrismQueryStats stats = {0};

	prism_query_set_adaptive_probing(true);
	prism_query_execute(
			&qs,
			vecs,
			k,
			nlist,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			false,
			&stats);
	prism_query_set_adaptive_probing(false);
	storage->ops = inner;

	ASSERT_TRUE(stats.stopped_early, "the scan stops early");
	ASSERT_TRUE(g_read_ahead_nruns > 0, "having read ahead");
	ASSERT_TRUE(
			g_read_ahead_nruns <= stats.clusters_scanned,
			"no more runs than the lists it scanned");

	prism_query_state_cleanup(&qs);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/*
 * The spilled-reference buffer has a byte budget. A routed cluster past it
 * keeps no reference and is gathered again when scanned, which must give
 * the same candidates as a buffer that holds every reference.
 */
TEST(spilled_probe_buffer_cap_keeps_results)
{
	uint32_t dim = 2048, nvecs = 320, nlist = 64, k = 5, nprobe = 20;
	float	*vecs = make_vectors(nvecs, dim, 7);

	PrismIndexConfig config = {
			.nlist		   = nlist,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build at 2048 should succeed");

	PrismQueryState full, capped;
	prism_query_state_init(&full, &idx->base, k, nlist);
	prism_query_state_init(&capped, &idx->base, k, nlist);
	capped.probe_refs_max = 3;

	for (uint32_t q = 0; q < 20; q++)
	{
		const float *query = vecs + (size_t)(q * 13) * dim;
		uint32_t	 n	   = prism_query_execute(
				&full,
				query,
				k,
				nprobe,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				NULL);
		uint32_t m = prism_query_execute(
				&capped,
				query,
				k,
				nprobe,
				VS_DISTANCE_MODE_ASYMMETRIC,
				true,
				false,
				NULL);

		ASSERT_EQ(n, m, "the cap does not change the candidate count");
		for (uint32_t i = 0; i < n; i++)
		{
			ASSERT_EQ(
					full.candidates[i].id,
					capped.candidates[i].id,
					"nor which candidates come back");
			ASSERT_FLOAT_EQ(
					full.candidates[i].distance,
					capped.candidates[i].distance,
					0.0f,
					"nor their distances");
		}
	}

	ASSERT_TRUE(full.probe_refs_cap > 3, "the probe set outgrew the cap");
	ASSERT_EQ(3u, capped.probe_refs_cap, "the capped buffer stops at it");

	prism_query_state_cleanup(&capped);
	prism_query_state_cleanup(&full);
	prism_index_destroy(idx);
}

/* Uncompressed centroids are whole vectors on a centroid page; where none
 * fits, the build refuses up front rather than failing mid-write. */
TEST(wide_dim_rejects_float_centroids)
{
	uint32_t dim = 4096, nvecs = 50;
	float	*vecs = make_vectors(nvecs, dim, 1);

	PrismIndexConfig config = {
			.nlist		   = 2,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_FLOAT,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	ASSERT_NULL(
			build_from_array(vecs, nvecs, dim, &config),
			"float32 centroids do not fit a page at 4096");
	config.centroid_fmt = PRISM_CENTROID_FMT_HALF;
	ASSERT_NULL(
			build_from_array(vecs, nvecs, dim, &config),
			"nor float16 past 4072");
}

TEST(wide_dim_rejects_non_fast_rotate)
{
	uint32_t dim = 3000, nvecs = 50;
	float	*vecs = make_vectors(nvecs, dim, 1);

	PrismIndexConfig config = {
			.nlist		   = 2,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	ASSERT_NULL(
			build_from_array(vecs, nvecs, dim, &config),
			"3000 = 8 * 375 is refused");
}

TEST(query_exec_null_fails)
{
	uint32_t ids[10];
	float	 query[32] = {0};
	ASSERT_EQ(
			prism_query_exec(
					NULL,
					query,
					10,
					5,
					VS_DISTANCE_MODE_ASYMMETRIC,
					true,
					ids),
			0,
			"null ctx should return 0");
}

TEST(query_exec_brute_force_path)
{
	uint32_t dim = 16, nvecs = 200, k = 5;
	float	*vecs = make_vectors(nvecs, dim, 55);

	/* No RaBitQ encoding — exercises brute-force L2 path */
	PrismIndexConfig config = {
			.nlist		  = 5,
			.metric		  = DISTANCE_L2,
			.centroid_fmt = PRISM_CENTROID_FMT_FLOAT,
	};

	PrismIndex	  *idx	= build_from_array(vecs, nvecs, dim, &config);
	PrismQueryCtx *qctx = prism_query_ctx_create(idx, k, 5);

	uint32_t result_ids[5];
	uint32_t count = prism_query_exec(
			qctx, vecs, k, 5, VS_DISTANCE_MODE_ASYMMETRIC, true, result_ids);

	ASSERT_EQ(count, k, "should return k results");
	for (uint32_t i = 0; i < count; i++)
		ASSERT_TRUE(result_ids[i] < nvecs, "result ID in range");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

/* ----------------------------------------------------------------
 * Bindings API tests
 * ---------------------------------------------------------------- */

TEST(bindings_create_destroy)
{
	float *vecs = make_vectors(500, 16, 42);

	PrismBuildInfo info;
	VsHandle	  *handle = vs_handle_create_from_array(
			 vecs,
			 500,
			 16,
			 5,
			 0,
			 "euclidean",
			 "rabitq",
			 NULL,
			 0,
			 0,
			 0.0,
			 0.0,
			 false,
			 NULL,
			 0,
			 1,
			 1,
			 &info);

	ASSERT_NOT_NULL(handle, "create should succeed");
	ASSERT_TRUE(info.nlist > 0, "should have clusters");
	ASSERT_EQ(info.nvecs, 500, "nvecs should match");
	ASSERT_TRUE(info.min_cluster > 0, "min cluster > 0");
	ASSERT_TRUE(info.max_cluster >= info.min_cluster, "max >= min");

	vs_handle_destroy(handle);
}

/*
 * An index with float16 references answers like a float32 one: inline at
 * 768 dimensions for both, and at 3072, where float32 references spill and
 * float16 ones stay inline. Each query is a stored vector, which re-ranking
 * must return first.
 *
 * The two builds have to cluster alike to be comparable. A build seeds its
 * centroids from the samples in the order the leader and the worker thread
 * scanned them, which is only the same every time when one scan chunk
 * holds every vector.
 */
static void
check_ref16_matches_ref32(VsTestResult *result, uint32_t dim)
{
	uint32_t  nvecs = PRISM_BUILD_SCAN_CHUNK, k = 10, nq = 20;
	float	 *vecs = make_vectors(nvecs, dim, 5);
	VsHandle *h[2];

	for (int r = 0; r < 2; r++)
	{
		h[r] = vs_handle_create_from_array(
				vecs,
				nvecs,
				dim,
				4,
				0,
				"euclidean",
				"rabitq",
				NULL,
				0,
				0,
				0.0,
				0.0,
				16,
				r == 1 ? "float16" : "float32",
				0,
				k,
				4,
				NULL);
		ASSERT_NOT_NULL(h[r], "create should succeed");
	}

	uint32_t same = 0;
	for (uint32_t q = 0; q < nq; q++)
	{
		const float *query = vecs + (size_t)q * 23 * dim;
		uint32_t	 ids[2][10];

		for (int r = 0; r < 2; r++)
		{
			uint32_t n = vs_handle_query(
					h[r], query, k, 4, "asymmetric", true, ids[r]);
			ASSERT_EQ(k, n, "k results");
			ASSERT_EQ(q * 23, ids[r][0], "the query vector comes first");
		}
		for (uint32_t i = 0; i < k; i++)
			for (uint32_t j = 0; j < k; j++)
				same += ids[0][i] == ids[1][j];
	}
	ASSERT_TRUE(same * 10 >= nq * k * 9, "nine in ten results are shared");

	vs_handle_destroy(h[0]);
	vs_handle_destroy(h[1]);
}

/* The build reports the reference format the index uses, which the flat
 * layout does not take from the request. */
TEST(bindings_report_the_reference_format)
{
	float		  *vecs		 = make_vectors(300, 16, 3);
	const char	  *layouts[] = {NULL, "flat"};
	const char	  *want[]	 = {"float16", "float32"};
	PrismBuildInfo info;

	for (int i = 0; i < 2; i++)
	{
		VsHandle *h = vs_handle_create_from_array(
				vecs,
				300,
				16,
				2,
				0,
				"euclidean",
				"rabitq",
				layouts[i],
				0,
				0,
				0.0,
				0.0,
				false,
				"float16",
				0,
				1,
				1,
				&info);
		ASSERT_NOT_NULL(h, "create should succeed");
		ASSERT_STR_EQ(
				want[i],
				info.posting_reference_format,
				"reported reference format");
		vs_handle_destroy(h);
	}
}

TEST(bindings_ref16_matches_ref32)
{
	check_ref16_matches_ref32(result, 768);
	check_ref16_matches_ref32(result, 3072);
}

TEST(bindings_query)
{
	uint32_t dim = 32, nvecs = 1000;
	float	*vecs = make_vectors(nvecs, dim, 42);

	VsHandle *handle = vs_handle_create_from_array(
			vecs,
			nvecs,
			dim,
			10,
			0,
			"euclidean",
			"rabitq",
			NULL,
			0,
			0,
			0.0,
			0.0,
			false,
			NULL,
			0,
			10,
			5,
			NULL);
	ASSERT_NOT_NULL(handle, "create should succeed");

	uint32_t result_ids[10];
	uint32_t count = vs_handle_query(
			handle, vecs, 10, 5, "asymmetric", true, result_ids);

	ASSERT_EQ(count, 10, "should return 10 results");
	ASSERT_TRUE(result_ids[0] < nvecs, "result ID in range");

	vs_handle_destroy(handle);
}

static uint64_t
test_now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * VS_NS_PER_SEC + (uint64_t)ts.tv_nsec;
}

/* The routing time of a query is measured, and is part of the query. */
static void
check_routing_time(VsTestResult *result, const char *posting_fmt)
{
	uint32_t dim = 32, nvecs = 1000;
	float	*vecs = make_vectors(nvecs, dim, 42);

	VsHandle *handle = vs_handle_create_from_array(
			vecs,
			nvecs,
			dim,
			10,
			0,
			"euclidean",
			"rabitq",
			posting_fmt,
			0,
			0,
			0.0,
			0.0,
			false,
			NULL,
			0,
			10,
			5,
			NULL);
	ASSERT_NOT_NULL(handle, "create should succeed");
	ASSERT_EQ(0, vs_handle_last_routing_ns(handle), "no query yet");
	ASSERT_EQ(0, vs_handle_last_routing_ns(NULL), "no handle");

	uint32_t result_ids[10];
	uint64_t start = test_now_ns();
	uint32_t count = vs_handle_query(
			handle, vecs, 10, 5, "asymmetric", true, result_ids);
	uint64_t elapsed = test_now_ns() - start;
	uint64_t routing = vs_handle_last_routing_ns(handle);

	ASSERT_EQ(10, count, "should return 10 results");
	ASSERT_TRUE(routing > 0, "routing was timed");
	ASSERT_TRUE(routing <= elapsed, "routing is part of the query");

	vs_handle_destroy(handle);
}

TEST(routing_time_paged)
{
	check_routing_time(result, "pages");
}

TEST(routing_time_flat)
{
	check_routing_time(result, "flat");
}

static VsHandle *
create_memory_handle(
		const float *vecs,
		uint32_t	 nvecs,
		uint32_t	 dim,
		const char	*posting_fmt,
		uint32_t	 max_nprobe)
{
	return vs_handle_create_from_array(
			vecs,
			nvecs,
			dim,
			2000,
			0,
			"euclidean",
			"rabitq",
			posting_fmt,
			0,
			0,
			0.0,
			0.0,
			false,
			NULL,
			0,
			10,
			max_nprobe,
			NULL);
}

/* A handle reports the memory its query context holds, which repeated
 * queries do not grow. */
static void
check_query_memory(VsTestResult *result, const char *posting_fmt)
{
	uint32_t dim = 16, nvecs = 4000;
	float	*vecs = make_vectors(nvecs, dim, 42);

	ASSERT_EQ(0, vs_handle_query_memory(NULL), "no handle");

	VsHandle *handle = create_memory_handle(vecs, nvecs, dim, posting_fmt, 5);
	ASSERT_NOT_NULL(handle, "create should succeed");
	size_t created = vs_handle_query_memory(handle);
	ASSERT_TRUE(created > 0, "the context holds memory before any query");

	/* Once warm, a repeated query leaves the figure where it was. */
	uint32_t result_ids[10];
	size_t	 warm = 0;

	for (int q = 0; q < 10; q++)
	{
		vs_handle_query(handle, vecs, 10, 5, "asymmetric", true, result_ids);
		if (q == 2)
			warm = vs_handle_query_memory(handle);
		else if (q > 2)
			ASSERT_EQ(warm, vs_handle_query_memory(handle), "no growth");
	}

	vs_handle_destroy(handle);
}

TEST(query_memory_paged)
{
	check_query_memory(result, "pages");
}

TEST(query_memory_flat)
{
	check_query_memory(result, "flat");
}

/* The paged query state sizes its buffers by max_nprobe in a child of
 * the query context, which the figure includes. */
TEST(query_memory_counts_query_state)
{
	uint32_t dim = 16, nvecs = 4000;
	float	*vecs = make_vectors(nvecs, dim, 42);

	VsHandle *small = create_memory_handle(vecs, nvecs, dim, "pages", 1);
	VsHandle *large = create_memory_handle(vecs, nvecs, dim, "pages", 2000);
	ASSERT_NOT_NULL(small, "create should succeed");
	ASSERT_NOT_NULL(large, "create should succeed");

	ASSERT_TRUE(
			vs_handle_query_memory(large) > vs_handle_query_memory(small),
			"a larger max_nprobe holds more");

	vs_handle_destroy(small);
	vs_handle_destroy(large);
}

TEST(bindings_query_above_default_limits)
{
	uint32_t dim = 16, nvecs = 2000, k = 150;
	float	*vecs = make_vectors(nvecs, dim, 7);

	VsHandle *handle = vs_handle_create_from_array(
			vecs,
			nvecs,
			dim,
			8,
			0,
			"euclidean",
			"float32",
			NULL,
			0,
			0,
			0.0,
			0.0,
			0,
			NULL,
			0,
			k,
			8,
			NULL);
	ASSERT_NOT_NULL(handle, "create should succeed");

	uint32_t result_ids[150];
	uint32_t count = vs_handle_query(
			handle, vecs, k, 8, "asymmetric", true, result_ids);

	ASSERT_EQ(count, k, "k above 100 is not clamped");
	ASSERT_TRUE(result_ids[0] < nvecs, "result ID in range");

	vs_handle_destroy(handle);
}

TEST(storage_rerank_clamps_tied_survivors)
{
	/* The rerank admits candidates against a threshold that only
	 * settles as better exact distances arrive, so ties at the
	 * keep-th distance can all survive extraction. The storage op
	 * must still return at most the keep results its callers sized
	 * their buffers for. */
	uint32_t dim = 8, nvecs = 1000, keep = 2;
	float	*vecs = make_vectors(nvecs, dim, 23);

	/* Squared L2 from the zero query: 1, 2.25, 2.25 (tie), 9. Only
	 * these four become candidates; the rest just feeds the build.
	 *
	 * Best first, so that by the time the second tied row arrives the
	 * threshold already sits at its distance. Admitting it is then the
	 * behaviour under test, rather than something the arrival order
	 * would have allowed anyway. */
	memset(vecs, 0, 4 * dim * sizeof(float));
	vecs[0 * dim] = 1.0f;
	vecs[1 * dim] = 1.5f;
	vecs[2 * dim] = 1.5f;
	vecs[3 * dim] = 3.0f;

	PrismIndexConfig config = {
			.nlist		   = 10,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	float query[8] = {0};

	/* The non-zero error makes the rerank recompute exact distances
	 * from the stored vectors. */
	uint32_t   ncand = 4;
	PrismTuple candidates[4];
	for (uint32_t i = 0; i < ncand; i++)
		candidates[i] = (PrismTuple){
				.distance = 0.0f,
				.error	  = 1.0f,
				.id		  = (uint64_t)i << 16,
		};

	/* Headroom beyond keep, so an overrun fails the assert below
	 * instead of corrupting the test's stack. */
	uint32_t order[8];
	Distance dists[8];
	uint32_t n = vs_storage_rerank(
			idx->base.posting_storage,
			query,
			dim,
			candidates,
			ncand,
			keep,
			false,
			order,
			dists);

	ASSERT_EQ(n, keep, "ties at the keep-th distance are clamped");
	ASSERT_TRUE(dists[0] == 1.0f, "best exact distance first");
	ASSERT_TRUE(dists[1] == 2.25f, "one of the tied pair second");

	/* Under keep_ties the pair straddling the keep-th distance comes
	 * back whole, so a caller sorting on another column sees both. */
	n = vs_storage_rerank(
			idx->base.posting_storage,
			query,
			dim,
			candidates,
			ncand,
			keep,
			true,
			order,
			dists);

	ASSERT_EQ(3, n, "keep_ties returns the run straddling keep");
	ASSERT_TRUE(dists[0] == 1.0f, "best exact distance still first");
	ASSERT_TRUE(dists[1] == 2.25f, "both tied rows follow it");
	ASSERT_TRUE(dists[2] == 2.25f, "both tied rows follow it");

	prism_index_destroy(idx);
}

TEST(storage_rerank_grows_tied_scratch)
{
	/* With more threshold survivors than the preallocated extraction
	 * buffer holds, the rerank must grow its scratch before writing
	 * the survivors, and still cap the returned count at keep. */
	uint32_t dim = 8, nvecs = 1000, nties = 257, keep = 257;
	uint32_t ncand = nties + 2;
	float	*vecs  = make_vectors(nvecs, dim, 29);

	/* vid 0 is worst, vids 1..nties tie, the last vid is best. */
	memset(vecs, 0, (size_t)ncand * dim * sizeof(float));
	vecs[0 * dim] = 3.0f;
	for (uint32_t i = 1; i <= nties; i++)
		vecs[i * dim] = 1.5f;
	vecs[(size_t)(ncand - 1) * dim] = 1.0f;

	PrismIndexConfig config = {
			.nlist		   = 10,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	float query[8] = {0};

	/* Worst first, ties, then best, so every tie is admitted. */
	PrismTuple *candidates = vs_alloc((size_t)ncand * sizeof(PrismTuple));
	for (uint32_t i = 0; i < ncand; i++)
		candidates[i] = (PrismTuple){
				.distance = 0.0f,
				.error	  = 1.0f,
				.id		  = (uint64_t)i << 16,
		};

	uint32_t *order = vs_alloc((size_t)(keep + 8) * sizeof(uint32_t));
	Distance *dists = vs_alloc((size_t)(keep + 8) * sizeof(Distance));
	uint32_t  n		= vs_storage_rerank(
			 idx->base.posting_storage,
			 query,
			 dim,
			 candidates,
			 ncand,
			 keep,
			 false,
			 order,
			 dists);

	ASSERT_EQ(n, keep, "grown extraction still caps at keep");
	ASSERT_TRUE(dists[0] == 1.0f, "best exact distance first");
	ASSERT_TRUE(dists[1] == 2.25f, "ties follow the best");
	ASSERT_TRUE(dists[keep - 1] == 2.25f, "ties fill the tail");

	/* The arena gives ASan no redzones, so an overflowing write into
	 * the old scratch would pass silently: check the growth itself. */
	ArrayPageStorage *aps = (ArrayPageStorage *)idx->base.posting_storage;
	ASSERT_TRUE(aps->rerank_cap >= ncand, "scratch grew past its default");

	prism_index_destroy(idx);
}

/* A rerank that ignores keep and returns extra survivors, standing in
 * for any storage whose extraction keeps ties past the k-th distance. */
static uint32_t
stub_rerank_returns_extra(
		VsStorage		 *self,
		const float		 *query,
		Dimension		  dim,
		const PrismTuple *candidates,
		uint32_t		  count,
		uint32_t		  keep,
		bool			  keep_ties,
		uint32_t		 *out_indices,
		Distance		 *out_distances)
{
	uint32_t n = keep + 3 < count ? keep + 3 : count;

	(void)self;
	(void)query;
	(void)dim;
	(void)candidates;
	(void)keep_ties;
	for (uint32_t i = 0; i < n; i++)
	{
		out_indices[i]	 = i;
		out_distances[i] = (Distance)i;
	}
	return n;
}

TEST(query_path_clamps_overlong_rerank)
{
	/* Whatever a storage rerank returns, the shared query path must
	 * cap the result count: its consumers size buffers to k. */
	uint32_t dim = 8, nvecs = 1000, k = 5, nprobe = 10;
	float	*vecs = make_vectors(nvecs, dim, 31);

	PrismIndexConfig config = {
			.nlist		   = 10,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
	};
	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "build should succeed");

	VsStorageOps stub_ops = *idx->base.posting_storage->ops;

	stub_ops.rerank				   = stub_rerank_returns_extra;
	idx->base.posting_storage->ops = &stub_ops;

	PrismQueryCtx *qctx = prism_query_ctx_create(idx, k, nprobe);
	ASSERT_NOT_NULL(qctx, "query ctx should succeed");

	/* Headroom, so a missing clamp fails the assert below instead of
	 * corrupting the test's stack. */
	uint32_t result_ids[16];
	uint32_t count = prism_query_exec(
			qctx,
			vecs,
			k,
			nprobe,
			VS_DISTANCE_MODE_ASYMMETRIC,
			true,
			result_ids);

	ASSERT_EQ(count, k, "a rerank surplus is clamped to k");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
}

TEST(posting_convert_aos_to_fastscan)
{
	uint32_t dim   = 32;
	uint32_t nvecs = 200;

	vs_distance_init();
	vs_rabitq_init_simd();
	vs_fastscan_init_simd();

	/* Build an AoS index (fastscan=false) */
	float *cvecs = make_vectors(nvecs, dim, 42);

	VsArraySource array_src;
	vs_array_source_init(&array_src, cvecs, nvecs, dim);

	PrismIndexConfig cfg = {
			.nlist		   = 5,
			.metric		   = DISTANCE_L2,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.fastscan	   = 0,
	};

	PrismIndex *idx = prism_index_build(&array_src.base, &cfg, NULL);
	ASSERT_NOT_NULL(idx, "AoS index built");
	ASSERT_TRUE(
			idx->first_posting != InvalidBlockNumber, "cluster 0 has pages");

	/* Count AoS entries for cluster 0 */
	uint32_t	aos_count = 0;
	BlockNumber blkno	  = idx->first_posting;
	while (blkno != InvalidBlockNumber)
	{
		Page page = idx->posting_storage.pages + (size_t)blkno * BLCKSZ;
		PrismPostingPageOpaque *op = prism_posting_opaque(page);
		aos_count += op->entry_count;
		blkno = op->next_blkno;
	}
	ASSERT_TRUE(aos_count > 0, "cluster 0 has entries");

	/* Convert cluster 0 to fastscan */
	bool		has_base;
	BlockNumber fs_head = prism_posting_convert_to_fastscan(
			&idx->posting_storage.base, idx->first_posting, dim, &has_base);
	ASSERT_TRUE(fs_head != InvalidBlockNumber, "fastscan chain created");
	ASSERT_FALSE(has_base, "the AoS list had no fastscan base");

	/* Converting the new chain again finds its fastscan base and writes
	 * nothing. */
	uint32_t pages_before = idx->posting_storage.next_blkno;
	ASSERT_EQ(
			InvalidBlockNumber,
			prism_posting_convert_to_fastscan(
					&idx->posting_storage.base, fs_head, dim, &has_base),
			"no second chain");
	ASSERT_TRUE(has_base, "the converted list has a fastscan base");
	ASSERT_EQ(
			pages_before,
			idx->posting_storage.next_blkno,
			"and no page is written");

	/* Count fastscan entries */
	uint32_t fs_count = 0;
	blkno			  = fs_head;
	while (blkno != InvalidBlockNumber)
	{
		Page page = idx->posting_storage.pages + (size_t)blkno * BLCKSZ;
		PrismPostingPageOpaque *op = prism_posting_opaque(page);
		ASSERT_TRUE(
				op->flags & PRISM_POSTING_PAGE_FASTSCAN,
				"converted page has fastscan flag");
		fs_count += op->entry_count;
		blkno = op->next_blkno;
	}
	ASSERT_EQ(fs_count, aos_count, "fastscan has same entry count as AoS");

	prism_index_destroy(idx);
}

TEST(bindings_query_fastscan)
{
	uint32_t dim = 32, nvecs = 1000;
	float	*vecs = make_vectors(nvecs, dim, 42);

	VsHandle *handle = vs_handle_create_from_array(
			vecs,
			nvecs,
			dim,
			10,
			0,
			"euclidean",
			"rabitq",
			NULL,
			0,
			0,
			0.0,
			0.0,
			16,
			NULL,
			0,
			10,
			5,
			NULL);
	ASSERT_NOT_NULL(handle, "fastscan create should succeed");

	uint32_t result_ids[10];
	uint32_t count = vs_handle_query(
			handle, vecs, 10, 5, "asymmetric", true, result_ids);

	ASSERT_EQ(count, 10, "should return 10 results");
	ASSERT_TRUE(result_ids[0] < nvecs, "result ID in range");

	vs_handle_destroy(handle);
}

TEST(bindings_angular_metric)
{
	uint32_t dim = 16, nvecs = 500;
	float	*vecs = make_vectors(nvecs, dim, 77);

	VsHandle *handle = vs_handle_create_from_array(
			vecs,
			nvecs,
			dim,
			5,
			0,
			"angular",
			"rabitq",
			NULL,
			0,
			0,
			0.0,
			0.0,
			false,
			NULL,
			0,
			5,
			5,
			NULL);
	ASSERT_NOT_NULL(handle, "angular create should succeed");

	uint32_t result_ids[5];
	uint32_t count = vs_handle_query(
			handle, vecs, 5, 5, "asymmetric", true, result_ids);

	ASSERT_TRUE(count > 0, "should return results");

	vs_handle_destroy(handle);
}

TEST(bindings_null_destroy)
{
	/* Should not crash */
	vs_handle_destroy(NULL);
	ASSERT_TRUE(true, "null destroy should not crash");
}

TEST(bindings_null_query)
{
	uint32_t ids[10];
	float	 query[32] = {0};
	ASSERT_EQ(
			vs_handle_query(NULL, query, 10, 5, "asymmetric", true, ids),
			0,
			"null handle should return 0");
}

TEST(bindings_symmetric_mode)
{
	uint32_t dim = 32, nvecs = 500;
	float	*vecs = make_vectors(nvecs, dim, 42);

	VsHandle *handle = vs_handle_create_from_array(
			vecs,
			nvecs,
			dim,
			5,
			0,
			"euclidean",
			"rabitq",
			NULL,
			0,
			0,
			0.0,
			0.0,
			false,
			NULL,
			0,
			5,
			5,
			NULL);

	uint32_t result_ids[5];
	uint32_t count =
			vs_handle_query(handle, vecs, 5, 5, "symmetric", true, result_ids);

	ASSERT_TRUE(count > 0, "symmetric query should return results");

	vs_handle_destroy(handle);
}

TEST(bindings_kmeans_params)
{
	float *vecs = make_vectors(500, 16, 42);

	PrismBuildInfo info;
	VsHandle	  *handle = vs_handle_create_from_array(
			 vecs,
			 500,
			 16,
			 5,
			 0,
			 "euclidean",
			 "rabitq",
			 NULL,
			 2,
			 20,
			 0.0,
			 0.0,
			 false,
			 NULL,
			 0,
			 1,
			 1,
			 &info);

	ASSERT_NOT_NULL(handle, "create with kmeans params should succeed");
	ASSERT_TRUE(info.nlist > 0, "should have clusters");

	vs_handle_destroy(handle);
}

/* ----------------------------------------------------------------
 * Regression: parallel fastscan build must not drop trailing partials
 * ---------------------------------------------------------------- */

/* Sum the entries actually written across all posting-list pages. */
static uint32_t
count_posting_entries(PrismIndex *idx)
{
	VsStorage *st	 = idx->base.posting_storage;
	uint32_t   total = 0;

	for (uint32_t c = 0; c < idx->nlist; c++)
	{
		prism_posting_chain_walk(
				st, idx->first_posting + c, sum_page_count, &total);
	}
	return total;
}

/*
 * Regression guard for the parallel fastscan build. Workers RaBitQ-encode
 * every vector and feed it to the cluster-keyed sorter; the leader builds each
 * list's fastscan pages from the merged stream, including the trailing
 * (under-full) group. With no SOAR/boundary replication every input vector is
 * written to the posting pages exactly once — walk the pages and require all
 * of them to survive (a dropped trailing entry would show up as written <
 * nvecs).
 */
TEST(parallel_fastscan_no_lost_partials)
{
	uint32_t dim = 32, nvecs = 10000;
	float	*vecs = make_vectors(nvecs, dim, 7);

	PrismIndexConfig config = {
			.nlist		   = 8,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.fastscan	   = 8,
			.nworkers	   = 4, /* force the shared parallel driver */
	};

	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "parallel fastscan build should succeed");

	uint32_t written = count_posting_entries(idx);
	ASSERT_EQ(
			nvecs,
			written,
			"every vector must be written to the posting pages (no dropped "
			"trailing partials)");

	verify_head_meta(result, idx);

	prism_index_destroy(idx);
}

/*
 * Build/query reachability tripwire: every indexed row should be
 * findable by the query router at a modest probe count. The build
 * places rows by exact centroid distance while queries route through
 * the compressed tree with exact candidate re-ranking, so a small
 * fraction of rows can sit one rank past a narrow probe set — the
 * floors below are calibrated with slack. A regression in build
 * placement (rows filed outside the query's reach) trips them long
 * before it costs measurable benchmark recall.
 */
TEST(paged_build_self_reachability)
{
	uint32_t dim = 24, nvecs = 20000;
	float	*vecs = make_vectors(nvecs, dim, 7);

	PrismIndexConfig config = {
			.nlist		   = 256,
			.metric		   = DISTANCE_L2,
			.centroid_fmt  = PRISM_CENTROID_FMT_RABITQ,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 2,
	};

	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "paged parallel build should succeed");

	PrismQueryCtx *qctx = prism_query_ctx_create(idx, 1, 16);

	uint32_t nq		 = 500;
	uint32_t hits_4	 = 0;
	uint32_t hits_16 = 0;
	for (uint32_t q = 0; q < nq; q++)
	{
		const float *self = vecs + (size_t)(q * (nvecs / nq)) * dim;
		uint32_t	 id;
		uint32_t	 got;

		got = prism_query_exec(
				qctx, self, 1, 4, VS_DISTANCE_MODE_ASYMMETRIC, true, &id);
		if (got == 1 && id == q * (nvecs / nq))
			hits_4++;

		got = prism_query_exec(
				qctx, self, 1, 16, VS_DISTANCE_MODE_ASYMMETRIC, true, &id);
		if (got == 1 && id == q * (nvecs / nq))
			hits_16++;
	}

	TEST_PRINT(
			"  self-reachability: np4 %u/%u, np16 %u/%u\n",
			hits_4,
			nq,
			hits_16,
			nq);
	/* Floors calibrated on this synthetic regime (uniform data, 1-bit
	 * routing at low dim is noisy): healthy builds measure ~65%/~85%.
	 * The sharper signal is the SLOPE — misplaced rows are unreachable
	 * at any probe count, so a placement regression flattens the curve
	 * (measured during the assignment-regression post-mortem: broken
	 * builds were rank-flat while healthy ones climbed steeply). */
	ASSERT_TRUE(
			hits_4 >= (nq * 50) / 100,
			"row placement must be reachable at nprobe 4 (>=50%)");
	ASSERT_TRUE(
			hits_16 >= (nq * 75) / 100,
			"row placement must be reachable at nprobe 16 (>=75%)");
	ASSERT_TRUE(
			hits_16 >= hits_4 + (nq * 5) / 100,
			"reachability must climb with nprobe (flat = misplaced rows)");

	prism_query_ctx_destroy(qctx);
	prism_index_destroy(idx);
	vs_free(vecs);
}

/*
 * Build-time assignment parity: the page-backed build descent must file
 * each row in its exact nearest cluster when the candidate pool covers
 * every leaf. The build scores the INTERNAL tree levels against the exact
 * float centroids collected during the streaming tree write
 * (PrismExactInternalCentroids) and exact-re-ranks the TOPK leaf finalists
 * against the head pages' full-precision pt_centroids; with nlist <=
 * PRISM_SECONDARY_TOPK the finalists cover ALL leaves, so the primary
 * assignment must equal a brute-force nearest-centroid scan exactly —
 * both sides compute the same metric kernel on the same rotated floats
 * (P^T preserves L2 and dot products alike). Parameterized over the
 * centroid format (each descent scores — and collects exact internal
 * centroids for — its own format branch) and the metric (inner product
 * must rank the finalists by -dot to match query-time routing, not L2).
 */
static void
check_paged_assignment_parity(
		VsTestResult *result, PrismCentroidFormat fmt, DistanceMetric metric)
{
	uint32_t dim = 24, nvecs = 3000;
	float	*vecs = make_vectors(nvecs, dim, 11);

	PrismIndexConfig config = {
			.nlist		   = 27,
			.fan_out	   = 3, /* 3-level tree: scored internal levels */
			.metric		   = metric,
			.centroid_fmt  = fmt,
			.encode_rabitq = true,
			.posting_fmt   = PRISM_POSTING_FMT_PAGES,
			.nworkers	   = 2,
			/* soar_lambda / boundary_epsilon left 0: no replication, so
			 * list membership identifies the primary assignment. */
	};

	PrismIndex *idx = build_from_array(vecs, nvecs, dim, &config);
	ASSERT_NOT_NULL(idx, "paged parallel build should succeed");
	ASSERT_TRUE(
			idx->base.nlevels >= 3,
			"tree must have scored internal levels (the exact ones)");
	ASSERT_TRUE(
			idx->nlist <= PRISM_SECONDARY_TOPK,
			"candidate pool must cover every leaf for exact parity");

	VsStorage *st = idx->base.posting_storage;

	/* Gather each cluster's encode reference (P^T * centroid) and each
	 * vector's assigned cluster from the posting pages. */
	float	 *pt_cents = vs_alloc((size_t)idx->nlist * dim * sizeof(float));
	uint32_t *assigned = vs_alloc(nvecs * sizeof(uint32_t));
	for (uint32_t i = 0; i < nvecs; i++)
		assigned[i] = UINT32_MAX;

	for (uint32_t c = 0; c < idx->nlist; c++)
	{
		BlockNumber blk = idx->first_posting + c;

		Page head = vs_storage_read_page(st, blk);
		memcpy(pt_cents + (size_t)c * dim,
			   prism_posting_pt_centroid(head),
			   (size_t)dim * sizeof(float));
		vs_storage_release_page(st, blk);

		while (blk != InvalidBlockNumber)
		{
			Page	 pg		 = vs_storage_read_page(st, blk);
			char	*content = prism_posting_page_content(pg, dim);
			uint32_t count	 = prism_posting_page_count(pg);

			for (uint32_t i = 0; i < count; i++)
			{
				const PrismPostingEntryHeader *e =
						prism_posting_entry_at(content, i, dim);
				uint32_t vid = prism_posting_get_vector_id(&e->meta.tid);
				ASSERT_TRUE(vid < nvecs, "tid decodes to a vector id");
				ASSERT_EQ(
						UINT32_MAX,
						assigned[vid],
						"no replication: one list per vector");
				assigned[vid] = c;
			}
			BlockNumber next = prism_posting_opaque(pg)->next_blkno;
			vs_storage_release_page(st, blk);
			blk = next;
		}
	}

	/* Brute-force nearest centroid in the rotated space, computed with
	 * the same kernel on the same floats the assign path used — so
	 * parity must be exact, not approximate. Inner product ranks by
	 * -dot, matching the query descent; the others by squared L2. */
	bool   rank_by_dot = (metric == DISTANCE_INNER_PRODUCT);
	float *pt_vec	   = vs_alloc((size_t)dim * sizeof(float));
	for (uint32_t i = 0; i < nvecs; i++)
	{
		vs_rabitq_rotate(idx->base.params, vecs + (size_t)i * dim, pt_vec);

		uint32_t best	   = 0;
		float	 best_dist = 0.0f;
		for (uint32_t c = 0; c < idx->nlist; c++)
		{
			const float *cand = pt_cents + (size_t)c * dim;
			float		 d = rank_by_dot ? -vs_dot_product(pt_vec, cand, dim)
										 : vs_l2_distance_squared(pt_vec, cand, dim);
			if (c == 0 || d < best_dist)
			{
				best_dist = d;
				best	  = c;
			}
		}
		ASSERT_EQ(
				best,
				assigned[i],
				"row must be filed in its exact nearest cluster");
	}

	vs_free(pt_vec);
	vs_free(pt_cents);
	vs_free(assigned);
	prism_index_destroy(idx);
	vs_free(vecs);
}

TEST(paged_build_assignment_parity)
{
	check_paged_assignment_parity(
			result, PRISM_CENTROID_FMT_RABITQ, DISTANCE_L2);
}

TEST(paged_build_assignment_parity_float)
{
	check_paged_assignment_parity(
			result, PRISM_CENTROID_FMT_FLOAT, DISTANCE_L2);
}

TEST(paged_build_assignment_parity_fastscan)
{
	check_paged_assignment_parity(
			result, PRISM_CENTROID_FMT_FASTSCAN, DISTANCE_L2);
}

TEST(paged_build_assignment_parity_ip)
{
	/* Rows must be filed in their -dot-nearest list, not L2-nearest:
	 * inner-product queries route by -dot, and a build/query metric
	 * mismatch misfiles every row whose two orders disagree. */
	check_paged_assignment_parity(
			result, PRISM_CENTROID_FMT_FLOAT, DISTANCE_INNER_PRODUCT);
}
