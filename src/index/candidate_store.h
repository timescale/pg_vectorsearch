/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * candidate_store.h - Scored candidates a scan has not reranked yet
 *
 * A candidate is a table row the scan has scored, with its approximate
 * distance. A scan scores many more candidates than it reranks. All of
 * them wait here, and the scan takes them out nearest first as it needs
 * some to rerank. A scan that is asked for more rows than its top-k can
 * so carry on without scoring anything again.
 *
 * A row can be scored more than once and then has several candidates
 * here. The store deduplicates them when they are taken, so that the
 * scan gets each row once.
 * What is in the store after a batch are the candidates left over from
 * the scoring so far.
 *
 * The scan reaches the store through PrismCandidateStoreOps, so a build
 * can keep the candidates where it suits it.
 */

#ifndef PRISM_CANDIDATE_STORE_H
#define PRISM_CANDIDATE_STORE_H

#include "algo/topk.h"
#include "core/idset.h"
#include "core/memory.h"

typedef struct PrismCandidateStore PrismCandidateStore;

/* At half load this limits the array store's id table to 256 KiB. */
#define PRISM_STORE_MAX_GIVEN 16384

typedef struct PrismCandidateStoreOps
{
	/*
	 * Give an empty store the candidates of a query. The store may keep
	 * the array and reorder it, so the caller leaves it alone and keeps
	 * it valid until the store is reset.
	 */
	void (*put)(
			PrismCandidateStore *store,
			VsTopKEntry			*candidates,
			uint32_t			 ncandidates);

	/*
	 * Remove the nearest candidates by approximate distance and return
	 * them deduplicated, at most max_unique of them. A candidate whose
	 * id was given before, in this call or an earlier one, is dropped.
	 * Finding max_unique candidates can mean removing many more than
	 * that. None come back once the store is empty.
	 *
	 * With `ordered` the candidates come nearest first, and a row that
	 * has several comes with its nearest. A caller that returns rows at
	 * their approximate distance needs that. Without it they come in no
	 * order and a row comes with any of its candidates, which saves the
	 * sort for a caller that reranks them anyway.
	 *
	 * The candidates stay valid until the next call on the store.
	 */
	const VsTopKEntry *(*take_unique)(
			PrismCandidateStore *store,
			uint32_t			 max_unique,
			bool				 ordered,
			uint32_t			*ntaken);

	/* Empty the store of candidates. */
	void (*reset)(PrismCandidateStore *store);
} PrismCandidateStoreOps;

/* What every backend has. A backend puts this first in its own struct. */
struct PrismCandidateStore
{
	const PrismCandidateStoreOps *ops;

	/* Owns the id set */
	VsMemCtx memctx;

	/* Ids of the candidates given in this query */
	VsIdSet	 given;
	uint32_t ngiven;
	uint32_t given_nslots;
};

/*
 * Make an empty store, with the backend that suits the build. Its memory
 * belongs to memctx and goes when that does.
 *
 * `expect_duplicates` says whether the index replicates rows, so that
 * the same row is commonly stored twice. It only tunes how much the
 * store sorts. Duplicates are removed whatever it says.
 */
PrismCandidateStore *
prism_candidate_store_create(VsMemCtx memctx, bool expect_duplicates);

/* Make an empty store that keeps its candidates in one array in memory. */
PrismCandidateStore *
prism_candidate_store_create_array(VsMemCtx memctx, bool expect_duplicates);

static inline void
prism_candidate_store_put(
		PrismCandidateStore *store,
		VsTopKEntry			*candidates,
		uint32_t			 ncandidates)
{
	store->ops->put(store, candidates, ncandidates);
}

static inline const VsTopKEntry *
prism_candidate_store_take_unique(
		PrismCandidateStore *store,
		uint32_t			 max_unique,
		bool				 ordered,
		uint32_t			*ntaken)
{
	return store->ops->take_unique(store, max_unique, ordered, ntaken);
}

/* Empty the store and forget which ids it has given. */
void prism_candidate_store_reset(PrismCandidateStore *store);

/*
 * For backends.
 */

/* Set up the part of a store that every backend has. */
void prism_candidate_store_init(
		PrismCandidateStore			 *store,
		const PrismCandidateStoreOps *ops,
		VsMemCtx					  memctx);

/*
 * Make room to mark nids more ids as given. The id set is a hash table
 * of a fixed size that does not grow when an id is added, so a backend
 * calls this before it marks ids, with the most it will mark before it
 * calls again. When the table is too small, a larger one replaces it
 * and takes over the ids marked so far.
 */
void
prism_candidate_store_reserve_given(PrismCandidateStore *store, uint32_t nids);

/*
 * Mark an id as given, and say whether this is the first time. Room for
 * it must have been reserved.
 */
static inline bool
prism_candidate_store_mark_given(PrismCandidateStore *store, uint64_t id)
{
	if (!vs_idset_test_add(&store->given, id))
		return false;
	store->ngiven++;
	return true;
}

#endif /* PRISM_CANDIDATE_STORE_H */
