/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * stage_shortlisting.c - Picks the scored tuples that are worth reranking
 */

#include <string.h>

#include "index/stage_shortlisting.h"

static PrismTuple *
shortlisting_take(PrismStage *stage)
{
	PrismShortlisting *shortlisting = (PrismShortlisting *)stage;

	if (!shortlisting->selected)
	{
		PrismQueryStats *stats	 = stage->estate->stats;
		uint64_t		 started = prism_now_ns();

		shortlisting->tuples = prism_candidate_store_take_unique(
				shortlisting->store,
				shortlisting->pool > 0 ? shortlisting->pool : UINT32_MAX,
				shortlisting->sorted ? PRISM_TAKE_SORTED : 0,
				&shortlisting->ntuples);
		shortlisting->selected = true;
		if (stats != NULL)
		{
			stats->shortlisted = shortlisting->ntuples;
			stats->posting_ns += prism_now_ns() - started;
		}
	}

	if (shortlisting->next == shortlisting->ntuples)
		return NULL;
	return &shortlisting->tuples[shortlisting->next++];
}

static void
shortlisting_reset(PrismStage *stage)
{
	PrismShortlisting *shortlisting = (PrismShortlisting *)stage;

	prism_candidate_store_reset(shortlisting->store);
	shortlisting->selected = false;
	shortlisting->tuples   = NULL;
	shortlisting->ntuples  = 0;
	shortlisting->next	   = 0;
}

static const PrismStageOps shortlisting_ops = {
		.take  = shortlisting_take,
		.reset = shortlisting_reset,
};

void
prism_shortlisting_init(
		PrismShortlisting *shortlisting, PrismExecState *estate)
{
	memset(shortlisting, 0, sizeof(*shortlisting));
	shortlisting->base.ops	  = &shortlisting_ops;
	shortlisting->base.estate = estate;
	shortlisting->store		  = prism_candidate_store_create(estate->memctx);
}

void
prism_shortlisting_begin(
		PrismShortlisting *shortlisting,
		PrismTuple		  *scored,
		uint32_t		   nscored,
		uint32_t		   pool,
		bool			   sorted)
{
	prism_stage_reset(&shortlisting->base);
	prism_candidate_store_put(shortlisting->store, scored, nscored);
	shortlisting->pool	 = pool;
	shortlisting->sorted = sorted;
}
