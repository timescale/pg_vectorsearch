/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * stage_shortlisting.c - Picks the scored tuples that are worth reranking
 */

#include <stdlib.h>
#include <string.h>

#include "index/stage_shortlisting.h"

static PrismTuple *
shortlisting_take(PrismStage *stage)
{
	PrismShortlisting *shortlisting = (PrismShortlisting *)stage;

	if (shortlisting->next == shortlisting->ntuples)
		return NULL;
	return &shortlisting->tuples[shortlisting->next++];
}

static void
shortlisting_reset(PrismStage *stage)
{
	PrismShortlisting *shortlisting = (PrismShortlisting *)stage;

	prism_candidate_store_reset(shortlisting->store);
	shortlisting->tuples  = NULL;
	shortlisting->ntuples = 0;
	shortlisting->next	  = 0;
}

static const PrismStageOps shortlisting_ops = {
		.take  = shortlisting_take,
		.reset = shortlisting_reset,
};

void
prism_shortlisting_init(PrismShortlisting *shortlisting, VsMemCtx memctx)
{
	memset(shortlisting, 0, sizeof(*shortlisting));
	shortlisting->base.ops = &shortlisting_ops;
	shortlisting->store	   = prism_candidate_store_create(memctx);
}

static int
compare_ids(const void *a, const void *b)
{
	uint64_t id_a = ((const PrismTuple *)a)->id;
	uint64_t id_b = ((const PrismTuple *)b)->id;

	return (id_a > id_b) - (id_a < id_b);
}

/* Move the exact tuples to the front, and sort the others by id. */
static void
sort_by_id(PrismTuple *tuples, uint32_t ntuples)
{
	uint32_t nexact = 0;

	for (uint32_t i = 0; i < ntuples; i++)
	{
		if (tuples[i].error != 0.0f)
			continue;

		PrismTuple exact = tuples[i];

		tuples[i]		 = tuples[nexact];
		tuples[nexact++] = exact;
	}
	if (nexact < ntuples)
		qsort(tuples + nexact, ntuples - nexact, sizeof(*tuples), compare_ids);
}

void
prism_shortlisting_begin(
		PrismShortlisting  *shortlisting,
		PrismTuple		   *scored,
		uint32_t			nscored,
		uint32_t			pool,
		PrismShortlistOrder order)
{
	prism_stage_reset(&shortlisting->base);
	prism_candidate_store_put(shortlisting->store, scored, nscored);

	shortlisting->tuples = prism_candidate_store_take_unique(
			shortlisting->store,
			pool > 0 ? pool : UINT32_MAX,
			order == PRISM_SHORTLIST_BY_DISTANCE ? PRISM_TAKE_SORTED : 0,
			&shortlisting->ntuples);
	if (order == PRISM_SHORTLIST_BY_ID)
		sort_by_id(shortlisting->tuples, shortlisting->ntuples);
}
