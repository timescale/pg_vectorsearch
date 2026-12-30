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

#include "index/candidate_store.h"
#include "index/stage.h"

typedef struct PrismShortlisting
{
	PrismStage base;

	PrismCandidateStore *store;
	uint32_t			 pool;
	bool				 grow_pool;
	bool				 sorted;

	/* The shortlist, made by the first take */
	bool			  selected;
	const PrismTuple *tuples;
	uint32_t		  ntuples;
	uint32_t		  next;
} PrismShortlisting;

/*
 * Set up a stage that returns the `pool` nearest tuples of the store, or
 * all of them when pool is 0. With grow_pool, a search that considered many
 * tuples gets a larger pool. The tuples come nearest first when `sorted` is
 * set, and otherwise in no particular order.
 *
 * The store has to be filled before the first take. The stage does not own
 * it, and the caller resets it after the query.
 */
void prism_shortlisting_init(
		PrismShortlisting	*shortlisting,
		PrismCandidateStore *store,
		uint32_t			 pool,
		bool				 grow_pool,
		bool				 sorted);

#endif /* PRISM_STAGE_SHORTLISTING_H */
