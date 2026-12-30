/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * stage_shortlisting.c - Picks the scored tuples that are worth reranking
 */

#include "index/stage_shortlisting.h"

static void
select_shortlist(PrismShortlisting *shortlisting)
{
	uint32_t pool = shortlisting->pool;

	/*
	 * Rerank at least an eighth of the tuples that the search found, unless
	 * the user has set the pool size. When the estimated distances are
	 * inaccurate, the search finds many tuples that could be among the
	 * nearest. Reranking only a few of them could miss some that are.
	 */
	if (shortlisting->grow_pool && pool < shortlisting->store->nconsidered / 8)
		pool = shortlisting->store->nconsidered / 8;

	shortlisting->tuples = prism_candidate_store_take_unique(
			shortlisting->store,
			pool > 0 ? pool : UINT32_MAX,
			shortlisting->sorted ? PRISM_TAKE_SORTED : 0,
			&shortlisting->ntuples);
	shortlisting->selected = true;
}

static void
shortlisting_begin(PrismStage *stage)
{
	PrismShortlisting *shortlisting = (PrismShortlisting *)stage;

	shortlisting->selected = false;
	shortlisting->tuples   = NULL;
	shortlisting->ntuples  = 0;
	shortlisting->next	   = 0;
}

static const PrismTuple *
shortlisting_take(PrismStage *stage)
{
	PrismShortlisting *shortlisting = (PrismShortlisting *)stage;

	if (!shortlisting->selected)
		select_shortlist(shortlisting);

	if (shortlisting->next == shortlisting->ntuples)
		return NULL;
	return &shortlisting->tuples[shortlisting->next++];
}

static const PrismStageOps shortlisting_ops = {
		.begin = shortlisting_begin,
		.take  = shortlisting_take,
};

void
prism_shortlisting_init(
		PrismShortlisting	*shortlisting,
		PrismCandidateStore *store,
		uint32_t			 pool,
		bool				 grow_pool,
		bool				 sorted)
{
	*shortlisting = (PrismShortlisting){
			.base.ops  = &shortlisting_ops,
			.store	   = store,
			.pool	   = pool,
			.grow_pool = grow_pool,
			.sorted	   = sorted,
	};
}
