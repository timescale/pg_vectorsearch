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

static PrismTuple
tuple(uint64_t id, Distance distance)
{
	return (PrismTuple){.id = id, .distance = distance};
}

TEST(store_takes_nearest_first)
{
	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx);

	PrismTuple tuples[] = {
			tuple(1, 5.0f),
			tuple(2, 1.0f),
			tuple(3, 4.0f),
			tuple(4, 2.0f),
			tuple(5, 3.0f),
	};
	prism_candidate_store_put(store, tuples, 5);

	uint32_t		  n;
	const PrismTuple *taken =
			prism_candidate_store_take_unique(store, 2, PRISM_TAKE_SORTED, &n);

	ASSERT_EQ(2, n, "two rows asked for, two given");
	ASSERT_EQ(2, taken[0].id, "the nearest comes first");
	ASSERT_EQ(4, taken[1].id, "then the next nearest");

	taken = prism_candidate_store_take_unique(
			store, 10, PRISM_TAKE_SORTED, &n);
	ASSERT_EQ(3, n, "the rest come when more are asked for than remain");
	ASSERT_EQ(5, taken[0].id, "in order");
	ASSERT_EQ(3, taken[1].id, "in order");
	ASSERT_EQ(1, taken[2].id, "in order");

	prism_candidate_store_take_unique(store, 10, PRISM_TAKE_SORTED, &n);
	ASSERT_EQ(0, n, "an empty store gives nothing");

	vs_memctx_delete(memctx);
}

/* A row stored under one id twice is given once, also across takes. */
TEST(store_gives_an_id_once)
{
	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx);

	PrismTuple tuples[] = {
			tuple(1, 1.0f),
			tuple(1, 1.5f),
			tuple(2, 2.0f),
			tuple(3, 3.0f),
			tuple(2, 3.5f),
			tuple(4, 4.0f),
	};
	prism_candidate_store_put(store, tuples, 6);

	uint32_t		  n;
	const PrismTuple *taken =
			prism_candidate_store_take_unique(store, 2, PRISM_TAKE_SORTED, &n);

	ASSERT_EQ(2, n, "two distinct rows");
	ASSERT_EQ(1, taken[0].id, "the nearest copy of row 1");
	ASSERT_FLOAT_EQ(1.0f, taken[0].distance, 0.0f, "at its distance");
	ASSERT_EQ(2, taken[1].id, "then row 2");

	taken = prism_candidate_store_take_unique(
			store, 10, PRISM_TAKE_SORTED, &n);
	ASSERT_EQ(2, n, "the second copy of row 2 is not given again");
	ASSERT_EQ(3, taken[0].id, "row 3");
	ASSERT_EQ(4, taken[1].id, "row 4");

	vs_memctx_delete(memctx);
}

/*
 * Many rows drained in small takes, with every id stored `copies` times.
 * Each id comes once, however many takes it needs. An ordered take gives
 * the ids in order. Any take gives nearer ids than the takes after it.
 */
static void
drain_in_small_takes(VsTestResult *result, uint32_t copies, bool ordered)
{
	enum
	{
		NIDS = 500
	};

	uint32_t	ntuples = NIDS * copies;
	VsMemCtx	memctx	= vs_memctx_create(NULL, "store test");
	PrismTuple *tuples = vs_memctx_alloc(memctx, ntuples * sizeof(PrismTuple));
	PrismCandidateStore *store = prism_candidate_store_create(memctx);

	/* A later copy is farther away. The rows are in a scattered order. */
	for (uint32_t i = 0; i < ntuples; i++)
	{
		uint32_t pos  = (uint32_t)(((uint64_t)i * 7919u) % ntuples);
		uint64_t id	  = pos % NIDS + 1;
		uint32_t copy = pos / NIDS;

		tuples[i] = tuple(id, (Distance)id + (Distance)copy * 0.1f);
	}
	prism_candidate_store_put(store, tuples, ntuples);

	uint64_t ngiven = 0;

	for (;;)
	{
		uint32_t		  n;
		const PrismTuple *taken = prism_candidate_store_take_unique(
				store, 7, ordered ? PRISM_TAKE_SORTED : 0, &n);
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
	drain_in_small_takes(result, 2, true);
}

TEST(store_drains_rows_stored_many_times)
{
	drain_in_small_takes(result, 6, true);
}

TEST(store_drains_rows_stored_once)
{
	drain_in_small_takes(result, 1, true);
}

/* A take that need not be ordered still gives the nearest ids, once. */
TEST(store_drains_unordered)
{
	drain_in_small_takes(result, 1, false);
	drain_in_small_takes(result, 2, false);
	drain_in_small_takes(result, 6, false);
}

/* Tuples tied at the end of a take still come by id, also across takes. */
TEST(store_sorts_ties_across_takes)
{
	enum
	{
		NTUPLES = 300
	};

	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx);
	PrismTuple			 tuples[NTUPLES];

	/* Ids in a scattered order, a hundred of them at each distance. */
	for (uint32_t i = 0; i < NTUPLES; i++)
	{
		uint32_t pos = (i * 7919u) % NTUPLES;

		tuples[i] = tuple(pos + 1, (Distance)(pos / 100));
	}
	prism_candidate_store_put(store, tuples, NTUPLES);

	uint32_t n;
	uint64_t last = 0;

	for (uint32_t max = 1;; max += 3)
	{
		const PrismTuple *taken = prism_candidate_store_take_unique(
				store, max, PRISM_TAKE_SORTED, &n);

		if (n == 0)
			break;
		for (uint32_t i = 0; i < n; i++)
		{
			last++;
			ASSERT_EQ(last, taken[i].id, "by distance, then by id");
		}
	}
	ASSERT_EQ(NTUPLES, last, "every tuple came");

	vs_memctx_delete(memctx);
}

/*
 * One id has many more candidates than a take asks for tuples, and they
 * are the nearest. The take skips them and still returns as many as asked.
 */
static void
skip_many_duplicates(VsTestResult *result, uint32_t flags)
{
	enum
	{
		NCOPIES = 2000,
		NIDS	= 50,
		NTAKE	= 10
	};

	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx);
	PrismTuple			*tuples =
			vs_memctx_alloc(memctx, (NCOPIES + NIDS) * sizeof(PrismTuple));

	for (uint32_t i = 0; i < NCOPIES; i++)
		tuples[NIDS + i] = tuple(1, 1.0f + (Distance)i / NCOPIES);
	for (uint32_t i = 0; i < NIDS; i++)
		tuples[i] = tuple(NIDS + 1 - i, (Distance)(NIDS + 1 - i));
	prism_candidate_store_put(store, tuples, NCOPIES + NIDS);

	uint32_t		  n;
	uint64_t		  id_sum = 0;
	const PrismTuple *taken =
			prism_candidate_store_take_unique(store, NTAKE, flags, &n);

	ASSERT_EQ(NTAKE, n, "as many as asked for");
	for (uint32_t i = 0; i < n; i++)
		id_sum += taken[i].id;
	ASSERT_EQ(NTAKE * (NTAKE + 1) / 2, id_sum, "the nearest ids, once each");

	vs_memctx_delete(memctx);
}

TEST(store_skips_many_duplicates)
{
	skip_many_duplicates(result, 0);
	skip_many_duplicates(result, PRISM_TAKE_SORTED);
}

/* A take without a bound gives every row, equal distances by id. */
TEST(store_takes_all_rows_at_once)
{
	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx);

	PrismTuple tuples[] = {
			tuple(9, 1.0f),
			tuple(3, 1.0f),
			tuple(5, 0.5f),
			tuple(7, 1.0f),
	};
	prism_candidate_store_put(store, tuples, 4);

	uint32_t		  n;
	const PrismTuple *taken = prism_candidate_store_take_unique(
			store, UINT32_MAX, PRISM_TAKE_SORTED, &n);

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
	PrismCandidateStore *store	= prism_candidate_store_create(memctx);

	PrismTuple first[] = {tuple(1, 1.0f), tuple(2, 2.0f)};
	uint32_t   n;

	prism_candidate_store_put(store, first, 2);
	prism_candidate_store_take_unique(store, 1, PRISM_TAKE_SORTED, &n);
	prism_candidate_store_reset(store);

	prism_candidate_store_take_unique(store, 10, PRISM_TAKE_SORTED, &n);
	ASSERT_EQ(0, n, "the row left behind is gone");

	PrismTuple		  again[] = {tuple(1, 3.0f)};
	const PrismTuple *taken;

	prism_candidate_store_put(store, again, 1);
	taken = prism_candidate_store_take_unique(
			store, 10, PRISM_TAKE_SORTED, &n);
	ASSERT_EQ(1, n, "an id given before the reset can be given again");
	ASSERT_EQ(1, taken[0].id, "it is the row put after the reset");

	vs_memctx_delete(memctx);
}

/* The hash table of ids is reused, so a small query after a large one must
 * still recognize duplicates, also when it takes more than once. */
TEST(store_gives_an_id_once_after_a_larger_query)
{
	enum
	{
		NLARGE = 5000,
		NSMALL = 200
	};

	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismCandidateStore *store	= prism_candidate_store_create(memctx);
	PrismTuple			*tuples = vs_alloc(NLARGE * sizeof(PrismTuple));
	uint32_t			 n;

	for (uint32_t i = 0; i < NLARGE; i++)
		tuples[i] = tuple(i + 1, (Distance)i);
	prism_candidate_store_put(store, tuples, NLARGE);
	prism_candidate_store_take_unique(store, NLARGE, PRISM_TAKE_SORTED, &n);
	ASSERT_EQ(NLARGE, n, "the large query");
	prism_candidate_store_reset(store);

	/* Each id twice, the second time after all of the first ones */
	for (uint32_t i = 0; i < NSMALL; i++)
		tuples[i] = tuple(i % (NSMALL / 2) + 1, (Distance)i);
	prism_candidate_store_put(store, tuples, NSMALL);

	uint32_t ntotal = 0;

	for (uint32_t want = 1;; want *= 3)
	{
		const PrismTuple *taken = prism_candidate_store_take_unique(
				store, want, PRISM_TAKE_SORTED, &n);

		if (n == 0)
			break;
		for (uint32_t i = 0; i < n; i++)
			ASSERT_EQ(ntotal + i + 1, taken[i].id, "the next new id");
		ntotal += n;
	}
	ASSERT_EQ(NSMALL / 2, ntotal, "each id came once");

	vs_free(tuples);
	vs_memctx_delete(memctx);
}

/* A caller can hold on to tuples while it takes more of them. */
TEST(store_does_not_move_tuples_it_returned)
{
	enum
	{
		NTUPLES = 300,
		TAKE	= 20
	};

	VsMemCtx			 memctx = vs_memctx_create(NULL, "store test");
	PrismTuple			 tuples[NTUPLES];
	PrismTuple			*held[NTUPLES];
	uint64_t			 ids[NTUPLES];
	uint32_t			 nheld = 0;
	PrismCandidateStore *store = prism_candidate_store_create(memctx);

	/* Every id twice, in a scattered order */
	for (uint32_t i = 0; i < NTUPLES; i++)
	{
		uint32_t pos = i * 7u % NTUPLES;

		tuples[i] = tuple(pos / 2 + 1, (Distance)pos);
	}
	prism_candidate_store_put(store, tuples, NTUPLES);

	for (;;)
	{
		uint32_t	n;
		PrismTuple *taken =
				prism_candidate_store_take_unique(store, TAKE, 0, &n);

		if (n == 0)
			break;
		for (uint32_t i = 0; i < n; i++)
		{
			held[nheld]		  = &taken[i];
			ids[nheld++]	  = taken[i].id;
			taken[i].distance = -1.0f;
		}
	}

	ASSERT_EQ(NTUPLES / 2, nheld, "each id once");
	for (uint32_t i = 0; i < nheld; i++)
	{
		ASSERT_EQ(ids[i], held[i]->id, "the tuple is where it was");
		ASSERT_TRUE(held[i]->distance == -1.0f, "with the change to it");
	}

	vs_memctx_delete(memctx);
}
