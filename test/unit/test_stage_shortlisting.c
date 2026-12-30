/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_stage_shortlisting.c - The shortlisting stage, alone
 */

#include <stdlib.h>

#include "index/stage_shortlisting.h"
#include "vs_test.h"

TEST_GROUP(StageShortlisting);
TEST_MEMCTX_FIXTURE();

typedef struct Rig
{
	VsMemCtx			 memctx;
	PrismCandidateStore *store;
	PrismShortlisting	 shortlisting;
} Rig;

static void
rig_open(Rig *r)
{
	r->memctx = vs_memctx_create(NULL, "shortlisting test");
	r->store  = prism_candidate_store_create(r->memctx);
}

static void
rig_close(Rig *r)
{
	vs_memctx_delete(r->memctx);
}

/* Start a query over the given tuples. */
static void
rig_begin(
		Rig		   *r,
		PrismTuple *tuples,
		uint32_t	ntuples,
		uint32_t	pool,
		bool		sorted)
{
	prism_candidate_store_reset(r->store);
	prism_candidate_store_put(r->store, tuples, ntuples);
	prism_shortlisting_init(&r->shortlisting, r->store, pool, false, sorted);
	prism_stage_begin(&r->shortlisting.base);
}

static PrismTuple
make_tuple(uint64_t id, Distance distance)
{
	return (PrismTuple){.id = id, .distance = distance};
}

/* Tuples 1..n at distance id, in the order of ids. */
static void
ascending(PrismTuple *tuples, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++)
		tuples[i] = make_tuple(i + 1, (Distance)(i + 1));
}

/* Take every tuple and note the first max ids. Returns how many came. */
static uint32_t
take_ids(PrismStage *stage, uint64_t *ids, uint32_t max)
{
	uint32_t		  n = 0;
	const PrismTuple *tuple;

	while ((tuple = prism_stage_take(stage)) != NULL)
	{
		if (n < max)
			ids[n] = tuple->id;
		n++;
	}
	return n;
}

static int
compare_ids(const void *a, const void *b)
{
	uint64_t x = *(const uint64_t *)a;
	uint64_t y = *(const uint64_t *)b;

	return (x > y) - (x < y);
}

TEST(shortlisting_returns_the_nearest_tuples)
{
	Rig		   r;
	PrismTuple tuples[] = {
			make_tuple(1, 5.0f),
			make_tuple(2, 1.0f),
			make_tuple(3, 4.0f),
			make_tuple(4, 2.0f),
			make_tuple(5, 3.0f),
	};
	uint64_t ids[8];

	rig_open(&r);
	rig_begin(&r, tuples, 5, 3, true);

	ASSERT_EQ(3, take_ids(&r.shortlisting.base, ids, 8), "three tuples");
	ASSERT_EQ(2, ids[0], "the nearest");
	ASSERT_EQ(4, ids[1], "then the next");
	ASSERT_EQ(5, ids[2], "and the third");

	ASSERT_NULL(prism_stage_take(&r.shortlisting.base), "and no more");
	rig_close(&r);
}

TEST(shortlisting_returns_a_replica_once_at_its_nearest)
{
	Rig		   r;
	PrismTuple tuples[] = {
			make_tuple(1, 3.0f),
			make_tuple(1, 1.0f),
			make_tuple(2, 2.0f),
	};
	const PrismTuple *tuple;

	rig_open(&r);
	rig_begin(&r, tuples, 3, 0, true);

	tuple = prism_stage_take(&r.shortlisting.base);
	ASSERT_NOT_NULL(tuple, "a tuple");
	ASSERT_EQ(1, tuple->id, "the one scored twice");
	ASSERT_EQ(1.0f, tuple->distance, "at the nearer of its distances");

	tuple = prism_stage_take(&r.shortlisting.base);
	ASSERT_NOT_NULL(tuple, "another");
	ASSERT_EQ(2, tuple->id, "the other");
	ASSERT_NULL(prism_stage_take(&r.shortlisting.base), "and no third");
	rig_close(&r);
}

/* The pool counts unique tuples, so replicas do not use it up. */
TEST(shortlisting_unordered_returns_the_nearest_unique_tuples)
{
	Rig		   r;
	PrismTuple tuples[] = {
			make_tuple(4, 4.0f),
			make_tuple(2, 1.5f),
			make_tuple(1, 1.2f),
			make_tuple(3, 3.0f),
			make_tuple(1, 1.0f),
			make_tuple(2, 1.7f),
	};
	uint64_t ids[8];

	rig_open(&r);
	rig_begin(&r, tuples, 6, 3, false);

	ASSERT_EQ(
			3, take_ids(&r.shortlisting.base, ids, 8), "as many as the pool");
	qsort(ids, 3, sizeof(ids[0]), compare_ids);
	for (uint32_t i = 0; i < 3; i++)
		ASSERT_EQ(i + 1, ids[i], "the nearest, each one once");
	rig_close(&r);
}

TEST(shortlisting_pool_of_zero_returns_everything)
{
	Rig		   r;
	PrismTuple tuples[50];
	uint64_t   ids[50];

	ascending(tuples, 50);
	rig_open(&r);
	rig_begin(&r, tuples, 50, 0, true);

	ASSERT_EQ(50, take_ids(&r.shortlisting.base, ids, 50), "all of them");
	rig_close(&r);
}

TEST(shortlisting_returns_nothing_without_tuples)
{
	Rig r;

	rig_open(&r);
	rig_begin(&r, NULL, 0, 10, true);
	ASSERT_NULL(prism_stage_take(&r.shortlisting.base), "nothing scored");
	rig_close(&r);
}

/* A query that stopped early leaves nothing behind. */
TEST(shortlisting_starts_over_with_a_new_query)
{
	Rig		   r;
	PrismTuple first[20];
	PrismTuple second[4];
	uint64_t   ids[20];

	ascending(first, 20);
	ascending(second, 4);
	rig_open(&r);
	rig_begin(&r, first, 20, 10, true);
	prism_stage_take(&r.shortlisting.base);
	prism_stage_take(&r.shortlisting.base);

	rig_begin(&r, second, 4, 10, true);
	ASSERT_EQ(4, take_ids(&r.shortlisting.base, ids, 20), "the new tuples");
	for (uint32_t i = 0; i < 4; i++)
		ASSERT_EQ(i + 1, ids[i], "ids the last query gave come again");
	rig_close(&r);
}

/* The stage begins before there is anything to select from. */
TEST(shortlisting_selects_on_the_first_take)
{
	Rig		   r;
	PrismTuple tuples[20];
	uint64_t   ids[20];

	ascending(tuples, 20);
	rig_open(&r);
	prism_shortlisting_init(&r.shortlisting, r.store, 3, false, true);
	prism_stage_begin(&r.shortlisting.base);
	prism_candidate_store_put(r.store, tuples, 20);

	ASSERT_EQ(3, take_ids(&r.shortlisting.base, ids, 20), "three tuples");
	ASSERT_EQ(1, ids[0], "from the nearest");
	rig_close(&r);
}

TEST(shortlisting_pool_grows_with_the_tuples_considered)
{
	PrismTuple tuples[20];
	uint64_t   ids[20];

	for (int grow = 0; grow <= 1; grow++)
	{
		Rig r;

		ascending(tuples, 20);
		rig_open(&r);
		prism_candidate_store_put(r.store, tuples, 20);
		r.store->nconsidered = 80;
		prism_shortlisting_init(&r.shortlisting, r.store, 3, grow, true);
		prism_stage_begin(&r.shortlisting.base);
		ASSERT_EQ(
				grow ? 10 : 3,
				take_ids(&r.shortlisting.base, ids, 20),
				"an eighth of those considered, if it may grow");
		rig_close(&r);
	}
}
