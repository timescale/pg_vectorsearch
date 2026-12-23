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

typedef struct PrismShortlisting
{
	PrismStage			 base;
	PrismCandidateStore *store;

	/* How many tuples to return, or 0 for all of them */
	uint32_t pool;
	bool	 sorted;

	/* The shortlist, made by the first take */
	bool			  selected;
	const PrismTuple *tuples;
	uint32_t		  ntuples;
	uint32_t		  next;
} PrismShortlisting;

void prism_shortlisting_init(PrismShortlisting *shortlisting, VsMemCtx memctx);

/*
 * Start a query with the tuples that its search scored. The stage returns
 * the `pool` nearest of them, or all when pool is 0. They come nearest
 * first when `sorted` is set, and otherwise in no particular order.
 *
 * The stage borrows the array and reorders it. The caller must not free it
 * before it has reset the stage.
 */
void prism_shortlisting_begin(
		PrismShortlisting *shortlisting,
		PrismTuple		  *scored,
		uint32_t		   nscored,
		uint32_t		   pool,
		bool			   sorted);

#endif /* PRISM_STAGE_SHORTLISTING_H */
