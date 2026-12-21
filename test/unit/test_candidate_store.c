/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_candidate_store.c - Unit tests for the candidate store
 */

#include "index/candidate_store.h"
#include "vs_test.h"

TEST_GROUP(CandidateStore);
TEST_MEMCTX_FIXTURE();

static VsTopKEntry
row(uint64_t id, Distance distance)
{
	return (VsTopKEntry){.id = id, .distance = distance};
}

TEST(store_takes_nearest_first)
{
	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx, true);

	VsTopKEntry rows[] = {
			row(1, 5.0f),
			row(2, 1.0f),
			row(3, 4.0f),
			row(4, 2.0f),
			row(5, 3.0f),
	};
	prism_candidate_store_put(store, rows, 5);

	uint32_t		   n;
	const VsTopKEntry *taken =
			prism_candidate_store_take_unique(store, 2, true, &n);

	ASSERT_EQ(2, n, "two rows asked for, two given");
	ASSERT_EQ(2, taken[0].id, "the nearest comes first");
	ASSERT_EQ(4, taken[1].id, "then the next nearest");

	taken = prism_candidate_store_take_unique(store, 10, true, &n);
	ASSERT_EQ(3, n, "the rest come when more are asked for than remain");
	ASSERT_EQ(5, taken[0].id, "in order");
	ASSERT_EQ(3, taken[1].id, "in order");
	ASSERT_EQ(1, taken[2].id, "in order");

	prism_candidate_store_take_unique(store, 10, true, &n);
	ASSERT_EQ(0, n, "an empty store gives nothing");

	vs_memctx_delete(memctx);
}

/* A row stored under one id twice is given once, also across takes. */
TEST(store_gives_an_id_once)
{
	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx, true);

	VsTopKEntry rows[] = {
			row(1, 1.0f),
			row(1, 1.5f),
			row(2, 2.0f),
			row(3, 3.0f),
			row(2, 3.5f),
			row(4, 4.0f),
	};
	prism_candidate_store_put(store, rows, 6);

	uint32_t		   n;
	const VsTopKEntry *taken =
			prism_candidate_store_take_unique(store, 2, true, &n);

	ASSERT_EQ(2, n, "two distinct rows");
	ASSERT_EQ(1, taken[0].id, "the nearest copy of row 1");
	ASSERT_FLOAT_EQ(1.0f, taken[0].distance, 0.0f, "at its distance");
	ASSERT_EQ(2, taken[1].id, "then row 2");

	taken = prism_candidate_store_take_unique(store, 10, true, &n);
	ASSERT_EQ(2, n, "the second copy of row 2 is not given again");
	ASSERT_EQ(3, taken[0].id, "row 3");
	ASSERT_EQ(4, taken[1].id, "row 4");

	vs_memctx_delete(memctx);
}

/*
 * Many rows drained in small takes, with every id stored `copies` times.
 * Each id comes once, whether one run holds enough distinct ids for a
 * take or the take has to go on into the next run. An ordered take gives
 * the ids in order. Any take gives nearer ids than the takes after it.
 */
static void
drain_in_small_takes(
		VsTestResult *result,
		uint32_t	  copies,
		bool		  expect_duplicates,
		bool		  ordered)
{
	enum
	{
		NIDS = 500
	};

	uint32_t	 nrows	= NIDS * copies;
	VsMemCtx	 memctx = vs_memctx_create(NULL, "store test");
	VsTopKEntry *rows	= vs_memctx_alloc(memctx, nrows * sizeof(VsTopKEntry));
	PrismCandidateStore *store =
			prism_candidate_store_create(memctx, expect_duplicates);

	/* A later copy is farther away. The rows are in a scattered order. */
	for (uint32_t i = 0; i < nrows; i++)
	{
		uint32_t pos = (uint32_t)(((uint64_t)i * 7919u) % nrows);
		uint64_t id	 = pos % NIDS + 1;

		rows[i] = row(id, (Distance)id + (Distance)(pos / NIDS) * 0.1f);
	}
	prism_candidate_store_put(store, rows, nrows);

	uint64_t ngiven = 0;

	for (;;)
	{
		uint32_t		   n;
		const VsTopKEntry *taken =
				prism_candidate_store_take_unique(store, 7, ordered, &n);
		bool seen[7] = {false};

		if (n == 0)
			break;
		ASSERT_TRUE(n <= 7, "no more rows than asked for");
		for (uint32_t i = 0; i < n; i++)
		{
			uint64_t rank = taken[i].id - ngiven - 1;

			ASSERT_TRUE(rank < n, "the take holds the next nearest ids");
			if (rank >= n)
				continue;
			ASSERT_TRUE(!seen[rank], "an id comes once");
			seen[rank] = true;
			if (ordered)
			{
				ASSERT_EQ(i, rank, "ids come in order");
				ASSERT_FLOAT_EQ(
						(Distance)taken[i].id,
						taken[i].distance,
						0.0f,
						"with the nearest copy");
			}
		}
		ngiven += n;
	}
	ASSERT_EQ(NIDS, ngiven, "every id was given");

	vs_memctx_delete(memctx);
}

TEST(store_drains_rows_stored_twice)
{
	drain_in_small_takes(result, 2, true, true);
}

TEST(store_drains_rows_stored_many_times)
{
	drain_in_small_takes(result, 6, true, true);
}

/* The store deduplicates even when it was told to expect no duplicates. */
TEST(store_drains_unexpected_duplicates)
{
	drain_in_small_takes(result, 2, false, true);
}

TEST(store_drains_rows_stored_once)
{
	drain_in_small_takes(result, 1, false, true);
}

/* A take that need not be ordered still gives the nearest ids, once. */
TEST(store_drains_unordered)
{
	drain_in_small_takes(result, 1, false, false);
	drain_in_small_takes(result, 2, true, false);
	drain_in_small_takes(result, 6, true, false);
}

/* The second copy of every id is far enough away to survive the switch
 * to in-place deduplication, including replicas of already returned ids. */
TEST(store_bounds_id_tracking)
{
	enum
	{
		NIDS = 3 * PRISM_STORE_MAX_GIVEN
	};

	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx, true);
	VsTopKEntry *rows = vs_memctx_alloc(memctx, 2 * NIDS * sizeof(*rows));

	for (uint32_t pass = 0; pass < 2; pass++)
	{
		for (uint32_t i = 0; i < NIDS; i++)
		{
			rows[2 * i]		= row(i, (Distance)(i + NIDS));
			rows[2 * i + 1] = row(i, (Distance)i);
		}
		prism_candidate_store_put(store, rows, 2 * NIDS);
		uint32_t expected = 0;
		uint32_t want	  = pass ? UINT32_MAX : 13;
		uint32_t n;

		do
		{
			const VsTopKEntry *taken =
					prism_candidate_store_take_unique(store, want, true, &n);
			ASSERT_TRUE(
					store->given_nslots <= 2 * PRISM_STORE_MAX_GIVEN,
					"the id table stays within its budget");
			for (uint32_t i = 0; i < n; i++)
			{
				ASSERT_EQ(expected, taken[i].id, "each id once in order");
				ASSERT_TRUE(
						taken[i].distance == (Distance)expected,
						"the nearest copy survives");
				expected++;
			}
		} while (n > 0);
		ASSERT_EQ(NIDS, expected, "every id is returned");
		prism_candidate_store_reset(store);
	}
	vs_memctx_delete(memctx);
}

/* A take without a bound gives every row, equal distances by id. */
TEST(store_takes_all_rows_at_once)
{
	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx, true);

	VsTopKEntry rows[] = {
			row(9, 1.0f),
			row(3, 1.0f),
			row(5, 0.5f),
			row(7, 1.0f),
	};
	prism_candidate_store_put(store, rows, 4);

	uint32_t		   n;
	const VsTopKEntry *taken =
			prism_candidate_store_take_unique(store, UINT32_MAX, true, &n);

	ASSERT_EQ(4, n, "every row is given");
	ASSERT_EQ(5, taken[0].id, "the nearest first");
	ASSERT_EQ(3, taken[1].id, "then the tied rows by id");
	ASSERT_EQ(7, taken[2].id, "then the tied rows by id");
	ASSERT_EQ(9, taken[3].id, "then the tied rows by id");

	vs_memctx_delete(memctx);
}

TEST(store_reset_forgets_rows_and_ids)
{
	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx, true);

	VsTopKEntry first[] = {row(1, 1.0f), row(2, 2.0f)};
	uint32_t	n;

	prism_candidate_store_put(store, first, 2);
	prism_candidate_store_take_unique(store, 1, true, &n);
	prism_candidate_store_reset(store);

	prism_candidate_store_take_unique(store, 10, true, &n);
	ASSERT_EQ(0, n, "the row left behind is gone");

	VsTopKEntry		   again[] = {row(1, 3.0f)};
	const VsTopKEntry *taken;

	prism_candidate_store_put(store, again, 1);
	taken = prism_candidate_store_take_unique(store, 10, true, &n);
	ASSERT_EQ(1, n, "an id given before the reset can be given again");
	ASSERT_EQ(1, taken[0].id, "it is the row put after the reset");

	vs_memctx_delete(memctx);
}
