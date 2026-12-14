/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_sample_cb.c - the parallel build's per-participant reservoir
 *
 * Under cosine, zero vectors are left out of the training sample. They must
 * also stay out of the reservoir's candidate count: if they were counted, a
 * run of them ahead of the real rows would shrink every later row's odds of
 * entering the reservoir and bias the sample toward the first rows that
 * filled it. A zero prefix must therefore leave the sample exactly as it is
 * without one.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "core/memory.h"
#include "index/parallel_build.h"
#include "vs_test.h"

TEST_GROUP(SampleCb);
TEST_MEMCTX_FIXTURE();

#define SC_DIM	 4
#define SC_MAX	 4
#define SC_ROWS	 64
#define SC_ZEROS 5000
#define SC_SEED	 0x5eed5eedULL

static void
feed_rows(SampleCbState *sc)
{
	ItemPointerData tid = {0};

	for (int i = 0; i < SC_ROWS; i++)
	{
		float vec[SC_DIM] = {(float)(i + 1), 1.0f, 0.0f, 0.0f};

		prism_sample_cb(sc, tid, vec);
	}
}

static void
feed_zeros(SampleCbState *sc, int n)
{
	ItemPointerData tid			 = {0};
	float			zero[SC_DIM] = {0};

	for (int i = 0; i < n; i++)
		prism_sample_cb(sc, tid, zero);
}

static SampleCbState
make_state(float *samples, DistanceMetric metric)
{
	return (SampleCbState){
			.samples	 = samples,
			.max_samples = SC_MAX,
			.rng		 = SC_SEED,
			.dim		 = SC_DIM,
			.metric		 = metric,
	};
}

/* Leading zero vectors change neither the cosine sample nor its odds. */
TEST(cosine_zero_prefix_does_not_bias_sample)
{
	float plain[SC_MAX * SC_DIM]	= {0};
	float prefixed[SC_MAX * SC_DIM] = {0};

	SampleCbState a = make_state(plain, DISTANCE_COSINE);
	SampleCbState b = make_state(prefixed, DISTANCE_COSINE);

	feed_rows(&a);
	feed_zeros(&b, SC_ZEROS);
	feed_rows(&b);

	ASSERT_EQ(SC_ROWS, (int)b.candidates, "zeros are not candidates");
	ASSERT_EQ(SC_ROWS + SC_ZEROS, (int)b.seen, "zeros are still scanned");
	ASSERT_EQ((int)a.count, (int)b.count, "same number kept");
	ASSERT_MEM_EQ(plain, prefixed, sizeof(plain), "same rows kept");
}

/*
 * A full reservoir keeps replacing rows. The expected rows come from running
 * Algorithm R by hand with this seed, so a sampler that keeps only the rows
 * that first filled it fails here.
 */
TEST(full_reservoir_replaces_rows)
{
	float		  samples[SC_MAX * SC_DIM] = {0};
	SampleCbState sc					   = make_state(samples, DISTANCE_L2);
	const float	  expected[SC_MAX]		   = {58.0f, 13.0f, 17.0f, 31.0f};

	feed_rows(&sc);

	ASSERT_EQ(SC_ROWS, (int)sc.candidates, "every row is a candidate");
	ASSERT_EQ(SC_MAX, (int)sc.count, "reservoir is full");
	for (int i = 0; i < SC_MAX; i++)
		ASSERT_FLOAT_EQ(expected[i], samples[i * SC_DIM], 0.0f, "sampled row");
}

/* Other metrics keep zero vectors as ordinary candidates. */
TEST(l2_zero_vectors_are_candidates)
{
	float		  samples[SC_MAX * SC_DIM] = {0};
	SampleCbState sc					   = make_state(samples, DISTANCE_L2);

	feed_zeros(&sc, SC_MAX);

	ASSERT_EQ(SC_MAX, (int)sc.candidates, "zeros are candidates");
	ASSERT_EQ(SC_MAX, (int)sc.count, "zeros fill the reservoir");
}

/*
 * Balancing the pool. Each sample's first element is its row number within
 * the participant's slot, so the test can tell which rows survived.
 */

#define BAL_MAX 100

static PrismDsmSamples *
make_pool(uint64_t candidates0, uint64_t candidates1)
{
	Size			 size = prism_dsm_samples_size(2, BAL_MAX, SC_DIM);
	PrismDsmSamples *pool = calloc(1, size);

	pool->nparticipants	 = 2;
	pool->max_per_worker = BAL_MAX;
	pool->dim			 = SC_DIM;

	prism_dsm_sample_candidates(pool)[0] = candidates0;
	prism_dsm_sample_candidates(pool)[1] = candidates1;

	for (int t = 0; t < 2; t++)
	{
		uint64_t candidates = prism_dsm_sample_candidates(pool)[t];
		uint32_t count = candidates < BAL_MAX ? (uint32_t)candidates : BAL_MAX;
		float	*samples = prism_dsm_worker_samples(pool, t);

		prism_dsm_sample_counts(pool)[t] = count;
		for (uint32_t i = 0; i < count; i++)
			samples[(size_t)i * SC_DIM] = (float)i;
	}
	return pool;
}

/* A participant that drew from a tenth of the rows keeps a tenth as many. */
TEST(balance_trims_to_the_lowest_sampling_rate)
{
	PrismDsmSamples *pool		   = make_pool(1000, 10000);
	const float		*samples	   = prism_dsm_worker_samples(pool, 0);
	bool			 seen[BAL_MAX] = {false};
	bool			 beyond_prefix = false;

	prism_pbuild_balance_samples(pool, SC_SEED);

	ASSERT_EQ(10, (int)prism_dsm_sample_counts(pool)[0], "trimmed share");
	ASSERT_EQ(BAL_MAX, (int)prism_dsm_sample_counts(pool)[1], "full share");

	for (int i = 0; i < 10; i++)
	{
		int row = (int)samples[(size_t)i * SC_DIM];

		ASSERT_TRUE(row >= 0 && row < BAL_MAX, "kept row is from the sample");
		ASSERT_FALSE(seen[row], "kept rows are distinct");
		seen[row] = true;
		if (row >= 10)
			beyond_prefix = true;
	}
	ASSERT_TRUE(beyond_prefix, "kept rows are not just the first ten");

	free(pool);
}

/* Nothing was left out of either sample, so there is nothing to balance. */
TEST(balance_keeps_samples_that_hold_every_row)
{
	PrismDsmSamples *pool = make_pool(40, BAL_MAX);

	prism_pbuild_balance_samples(pool, SC_SEED);

	ASSERT_EQ(40, (int)prism_dsm_sample_counts(pool)[0], "kept whole");
	ASSERT_EQ(BAL_MAX, (int)prism_dsm_sample_counts(pool)[1], "kept whole");

	free(pool);
}

/* A sample that holds every row is still trimmed to the pool's rate. */
TEST(balance_trims_a_sample_that_holds_every_row)
{
	PrismDsmSamples *pool = make_pool(40, 1000);

	prism_pbuild_balance_samples(pool, SC_SEED);

	ASSERT_EQ(4, (int)prism_dsm_sample_counts(pool)[0], "a tenth of 40");
	ASSERT_EQ(BAL_MAX, (int)prism_dsm_sample_counts(pool)[1], "full share");

	free(pool);
}

/*
 * A share below one row is kept with a probability equal to the share, so
 * four rows at a tenth each survive in about four pools out of ten.
 */
TEST(balance_rounds_a_fractional_share_at_random)
{
	int kept = 0;

	for (uint64_t seed = 0; seed < 1000; seed++)
	{
		PrismDsmSamples *pool = make_pool(4, 1000);
		uint32_t		 count;

		prism_pbuild_balance_samples(pool, seed);
		count = prism_dsm_sample_counts(pool)[0];

		ASSERT_TRUE(count <= 1, "share rounds to zero or one row");
		ASSERT_EQ(
				BAL_MAX, (int)prism_dsm_sample_counts(pool)[1], "full share");
		kept += (int)count;
		free(pool);
	}
	ASSERT_TRUE(kept > 340 && kept < 460, "kept in about 40% of the pools");
}
