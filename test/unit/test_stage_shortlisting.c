/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_stage_shortlisting.c - The shortlisting stage, alone
 */

#include "index/stage_shortlisting.h"
#include "vs_test.h"

TEST_GROUP(StageShortlisting);
TEST_MEMCTX_FIXTURE();

typedef struct Rig
{
	VsMemCtx		  memctx;
	PrismShortlisting shortlisting;
} Rig;

static void
rig_open(Rig *r)
{
	r->memctx = vs_memctx_create(NULL, "shortlisting test");
	prism_shortlisting_init(&r->shortlisting, r->memctx);
}

static void
rig_close(Rig *r)
{
	vs_memctx_delete(r->memctx);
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
	prism_shortlisting_begin(
			&r.shortlisting, tuples, 5, 3, PRISM_SHORTLIST_BY_DISTANCE);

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
	prism_shortlisting_begin(
			&r.shortlisting, tuples, 3, 0, PRISM_SHORTLIST_BY_DISTANCE);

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
TEST(shortlisting_by_id_returns_the_nearest_unique_tuples)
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

	for (uint32_t i = 0; i < 6; i++)
		tuples[i].error = 0.5f;
	rig_open(&r);
	prism_shortlisting_begin(
			&r.shortlisting, tuples, 6, 3, PRISM_SHORTLIST_BY_ID);

	ASSERT_EQ(
			3, take_ids(&r.shortlisting.base, ids, 8), "as many as the pool");
	for (uint32_t i = 0; i < 3; i++)
		ASSERT_EQ(i + 1, ids[i], "the nearest, each one once");
	rig_close(&r);
}

TEST(shortlisting_by_id_returns_exact_tuples_first)
{
	Rig		   r;
	PrismTuple tuples[6];
	uint64_t   ids[8];

	ascending(tuples, 6);
	for (uint32_t i = 0; i < 6; i++)
		tuples[i].error = i == 2 || i == 4 ? 0.0f : 0.5f;
	rig_open(&r);
	prism_shortlisting_begin(
			&r.shortlisting, tuples, 6, 0, PRISM_SHORTLIST_BY_ID);

	ASSERT_EQ(6, take_ids(&r.shortlisting.base, ids, 8), "all of them");
	ASSERT_EQ(8, ids[0] + ids[1], "first the two exact ones, 3 and 5");
	ASSERT_EQ(1, ids[2], "then the others by id");
	ASSERT_EQ(2, ids[3], "then the others by id");
	ASSERT_EQ(4, ids[4], "then the others by id");
	ASSERT_EQ(6, ids[5], "then the others by id");
	rig_close(&r);
}

TEST(shortlisting_unordered_returns_the_nearest_tuples)
{
	Rig		   r;
	PrismTuple tuples[20];
	uint64_t   ids[20];
	uint64_t   sum = 0;

	ascending(tuples, 20);
	rig_open(&r);
	prism_shortlisting_begin(
			&r.shortlisting, tuples, 20, 4, PRISM_SHORTLIST_UNORDERED);

	ASSERT_EQ(4, take_ids(&r.shortlisting.base, ids, 20), "four tuples");
	for (uint32_t i = 0; i < 4; i++)
	{
		ASSERT_TRUE(ids[i] <= 4, "from the nearest");
		sum += ids[i];
	}
	ASSERT_EQ(10, sum, "each one once");
	rig_close(&r);
}

TEST(shortlisting_pool_of_zero_returns_everything)
{
	Rig		   r;
	PrismTuple tuples[50];
	uint64_t   ids[50];

	ascending(tuples, 50);
	rig_open(&r);
	prism_shortlisting_begin(
			&r.shortlisting, tuples, 50, 0, PRISM_SHORTLIST_BY_DISTANCE);

	ASSERT_EQ(50, take_ids(&r.shortlisting.base, ids, 50), "all of them");
	rig_close(&r);
}

TEST(shortlisting_returns_nothing_without_tuples)
{
	Rig r;

	rig_open(&r);
	ASSERT_NULL(prism_stage_take(&r.shortlisting.base), "before a query");

	prism_shortlisting_begin(
			&r.shortlisting, NULL, 0, 10, PRISM_SHORTLIST_BY_DISTANCE);
	ASSERT_NULL(prism_stage_take(&r.shortlisting.base), "nothing scored");
	rig_close(&r);
}

/* A query that stopped early leaves nothing behind. */
TEST(shortlisting_begin_starts_over)
{
	Rig		   r;
	PrismTuple first[20];
	PrismTuple second[4];
	uint64_t   ids[20];

	ascending(first, 20);
	ascending(second, 4);
	rig_open(&r);
	prism_shortlisting_begin(
			&r.shortlisting, first, 20, 10, PRISM_SHORTLIST_BY_DISTANCE);
	prism_stage_take(&r.shortlisting.base);
	prism_stage_take(&r.shortlisting.base);

	prism_shortlisting_begin(
			&r.shortlisting, second, 4, 10, PRISM_SHORTLIST_BY_DISTANCE);
	ASSERT_EQ(4, take_ids(&r.shortlisting.base, ids, 20), "the new tuples");
	for (uint32_t i = 0; i < 4; i++)
		ASSERT_EQ(i + 1, ids[i], "ids the last query gave come again");
	rig_close(&r);
}

TEST(shortlisting_reset_empties_it)
{
	Rig		   r;
	PrismTuple tuples[20];

	ascending(tuples, 20);
	rig_open(&r);
	prism_shortlisting_begin(
			&r.shortlisting, tuples, 20, 10, PRISM_SHORTLIST_BY_DISTANCE);
	prism_stage_take(&r.shortlisting.base);

	prism_stage_reset(&r.shortlisting.base);
	ASSERT_NULL(prism_stage_take(&r.shortlisting.base), "it is empty");
	rig_close(&r);
}
