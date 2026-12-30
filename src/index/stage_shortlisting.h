/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * stage_shortlisting.h - Picks the scored tuples that are worth reranking
 *
 * A search scores many more tuples than the query asks for, and their
 * distances are estimates. Reranking computes the exact distance, but has
 * to fetch the vector to do so, which is too expensive to do for all of
 * them. Shortlisting returns only the nearest by estimated distance, and
 * each id once even if replicas made the search score it several times.
 */

#ifndef PRISM_STAGE_SHORTLISTING_H
#define PRISM_STAGE_SHORTLISTING_H

#include "core/memory.h"
#include "index/candidate_store.h"
#include "index/stage.h"

typedef enum PrismShortlistOrder
{
	/* Nearest first */
	PRISM_SHORTLIST_BY_DISTANCE,
	/*
	 * By id, for a rerank that reads the vectors in that order. Tuples
	 * whose distance is exact come before all others, since their vectors
	 * are not needed.
	 */
	PRISM_SHORTLIST_BY_ID,
	/* No particular order, which is the cheapest */
	PRISM_SHORTLIST_UNORDERED,
} PrismShortlistOrder;

typedef struct PrismShortlisting
{
	PrismStage			 base;
	PrismCandidateStore *store;

	/* The shortlist, which is in the store */
	PrismTuple *tuples;
	uint32_t	ntuples;
	uint32_t	next;
} PrismShortlisting;

void prism_shortlisting_init(PrismShortlisting *shortlisting, VsMemCtx memctx);

/*
 * Start a query with the tuples that its search scored. This picks the
 * `pool` nearest of them, or all when pool is 0, for the stage to return
 * in the given order.
 *
 * The stage borrows the array and reorders it. The caller must not free it
 * before it has reset the stage.
 */
void prism_shortlisting_begin(
		PrismShortlisting  *shortlisting,
		PrismTuple		   *scored,
		uint32_t			nscored,
		uint32_t			pool,
		PrismShortlistOrder order);

#endif /* PRISM_STAGE_SHORTLISTING_H */
