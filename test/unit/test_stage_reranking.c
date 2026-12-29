/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_stage_reranking.c - The reranking stage, alone
 *
 * A fake stage below gives out a fixed array of tuples, and a fake storage
 * looks exact distances up in a table.
 */

#include <math.h>

#include "index/stage_reranking.h"
#include "vs_test.h"

TEST_GROUP(StageReranking);
TEST_MEMCTX_FIXTURE();

typedef struct FakeStage
{
	PrismStage	base;
	PrismTuple *tuples;
	uint32_t	ntuples;
	uint32_t	next;
} FakeStage;

/* Not inlined, because an optimizing build then warns about calls through
 * ops that it guessed the target of. */
__attribute__((noinline)) static PrismTuple *
fake_stage_take(PrismStage *stage)
{
	FakeStage *fake = (FakeStage *)stage;

	if (fake->next == fake->ntuples)
		return NULL;
	return &fake->tuples[fake->next++];
}

__attribute__((noinline)) static void
fake_stage_reset(PrismStage *stage)
{
	FakeStage *fake = (FakeStage *)stage;

	fake->ntuples = 0;
	fake->next	  = 0;
}

static const PrismStageOps fake_stage_ops = {
		.take  = fake_stage_take,
		.reset = fake_stage_reset,
};

/* The row with this id is not visible */
#define INVISIBLE_ID 3

typedef struct FakeStorage
{
	VsStorage		base;
	const Distance *exact; /* by id */
	uint32_t		ncalls;
} FakeStorage;

__attribute__((noinline)) static uint32_t
fake_storage_rerank(
		VsStorage	*self,
		const float *query,
		Dimension	 dim,
		PrismTuple **tuples,
		uint32_t	 ntuples)
{
	FakeStorage *fake = (FakeStorage *)self;
	uint32_t	 n	  = 0;

	(void)query;
	(void)dim;
	fake->ncalls++;
	for (uint32_t i = 0; i < ntuples; i++)
	{
		PrismTuple *tuple = tuples[i];

		if (tuple->id == INVISIBLE_ID)
			continue;
		tuple->distance = fake->exact[tuple->id];
		tuple->error	= 0.0f;
		tuples[n++]		= tuple;
	}
	return n;
}

static const VsStorageOps fake_storage_ops = {.rerank = fake_storage_rerank};

typedef struct Rig
{
	PrismExecState	estate;
	PrismQueryStats stats;
	FakeStage		child;
	FakeStorage		storage;
	PrismReranking	reranking;
} Rig;

static void
rig_open(Rig *r, const Distance *exact)
{
	*r		  = (Rig){.child.base.ops	= &fake_stage_ops,
					  .storage.base.ops = &fake_storage_ops,
					  .storage.exact	= exact};
	r->estate = (PrismExecState){
			.memctx	 = vs_memctx_create(NULL, "reranking test"),
			.storage = &r->storage.base,
			.stats	 = &r->stats,
	};
	prism_reranking_init(&r->reranking, &r->estate, &r->child.base);
}

static void
rig_close(Rig *r)
{
	vs_memctx_delete(r->estate.memctx);
}

/* Let the stage below give out tuples 0..n-1, at estimated distances. */
static void
rig_load(Rig *r, PrismTuple *tuples, uint32_t n)
{
	for (uint32_t i = 0; i < n; i++)
		tuples[i] = (PrismTuple){.id = i, .distance = 100.0f, .error = 0.5f};
	r->child.tuples	 = tuples;
	r->child.ntuples = n;
	r->child.next	 = 0;
}

TEST(reranking_returns_exact_distances)
{
	Rig				  r;
	const Distance	  exact[] = {9.0f, 8.0f, 7.0f};
	PrismTuple		  tuples[3];
	const PrismTuple *tuple;
	uint32_t		  n = 0;

	rig_open(&r, exact);
	rig_load(&r, tuples, 3);

	while ((tuple = prism_stage_take(&r.reranking.base)) != NULL)
	{
		ASSERT_EQ(exact[tuple->id], tuple->distance, "the exact distance");
		ASSERT_EQ(0.0f, tuple->error, "which has no error");
		ASSERT_TRUE(tuple == &tuples[tuple->id], "in the tuple itself");
		n++;
	}
	ASSERT_EQ(3, n, "for every tuple");
	ASSERT_EQ(1, r.storage.ncalls, "all fetched at once");
	rig_close(&r);
}

TEST(reranking_drops_tuples_it_cannot_rank)
{
	Rig				  r;
	const Distance	  exact[] = {NAN, 8.0f, INFINITY, 6.0f, 5.0f};
	PrismTuple		  tuples[5];
	const PrismTuple *tuple;

	rig_open(&r, exact);
	rig_load(&r, tuples, 5);

	tuple = prism_stage_take(&r.reranking.base);
	ASSERT_NOT_NULL(tuple, "a tuple");
	ASSERT_EQ(1, tuple->id, "the first with a distance");
	tuple = prism_stage_take(&r.reranking.base);
	ASSERT_NOT_NULL(tuple, "another");
	ASSERT_EQ(4, tuple->id, "the one after the invisible row");
	ASSERT_NULL(prism_stage_take(&r.reranking.base), "and no more");
	rig_close(&r);
}

TEST(reranking_returns_nothing_without_tuples)
{
	Rig r;

	rig_open(&r, NULL);
	ASSERT_NULL(prism_stage_take(&r.reranking.base), "no tuple");
	ASSERT_EQ(0, r.storage.ncalls, "and nothing to fetch");
	rig_close(&r);
}

TEST(reranking_reset_starts_over)
{
	Rig				  r;
	const Distance	  exact[] = {9.0f, 8.0f, 7.0f};
	PrismTuple		  tuples[3];
	const PrismTuple *tuple;

	rig_open(&r, exact);
	rig_load(&r, tuples, 3);
	prism_stage_take(&r.reranking.base);

	prism_stage_reset(&r.reranking.base);
	ASSERT_EQ(0, r.child.ntuples, "the stage below is reset too");
	ASSERT_NULL(prism_stage_take(&r.reranking.base), "nothing is left");

	prism_stage_reset(&r.reranking.base);
	rig_load(&r, tuples, 1);
	tuple = prism_stage_take(&r.reranking.base);
	ASSERT_NOT_NULL(tuple, "the tuple of the next query");
	ASSERT_EQ(9.0f, tuple->distance, "is reranked");
	ASSERT_NULL(prism_stage_take(&r.reranking.base), "and is the only one");
	rig_close(&r);
}
