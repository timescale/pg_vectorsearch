/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * stage_reranking.c - Computes the exact distance of tuples
 */

#include <math.h>
#include <string.h>

#include "index/stage_reranking.h"

/* Take every tuple from the stage below and compute its exact distance. */
static void
rerank_all(PrismReranking *reranking)
{
	const PrismExecState *estate = reranking->base.estate;
	PrismTuple			 *tuple;
	uint32_t			  n = 0;

	while ((tuple = prism_stage_take(reranking->base.child)) != NULL)
	{
		reranking->tuples = vs_array_ensure_capacity(
				estate->memctx,
				reranking->tuples,
				&reranking->capacity,
				n + 1,
				sizeof(PrismTuple *));
		reranking->tuples[n++] = tuple;
	}
	if (n == 0)
		return;

	uint64_t started = prism_now_ns();

	n = vs_storage_rerank(
			estate->storage, estate->query, estate->dim, reranking->tuples, n);

	/* A vector without a direction has no cosine distance (NaN), and
	 * cannot be ranked. */
	for (uint32_t i = 0; i < n; i++)
		if (reranking->tuples[i]->distance < INFINITY)
			reranking->tuples[reranking->ntuples++] = reranking->tuples[i];

	if (estate->stats != NULL)
		estate->stats->rerank_ns += prism_now_ns() - started;
}

static PrismTuple *
reranking_take(PrismStage *stage)
{
	PrismReranking *reranking = (PrismReranking *)stage;

	if (!reranking->reranked)
	{
		rerank_all(reranking);
		reranking->reranked = true;
	}

	if (reranking->next == reranking->ntuples)
		return NULL;
	return reranking->tuples[reranking->next++];
}

static void
reranking_reset(PrismStage *stage)
{
	PrismReranking *reranking = (PrismReranking *)stage;

	reranking->reranked = false;
	reranking->ntuples	= 0;
	reranking->next		= 0;
}

static const PrismStageOps reranking_ops = {
		.take  = reranking_take,
		.reset = reranking_reset,
};

void
prism_reranking_init(
		PrismReranking *reranking, PrismExecState *estate, PrismStage *child)
{
	memset(reranking, 0, sizeof(*reranking));
	reranking->base.ops	   = &reranking_ops;
	reranking->base.estate = estate;
	reranking->base.child  = child;
}
