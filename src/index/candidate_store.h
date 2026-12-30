/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * candidate_store.h - Holds candidate tuples and returns them by rank
 *
 * The candidate store holds the tuples that a search has scored, and
 * returns the nearest of them. An index with replicas can score the same
 * vector more than once, which gives several candidates with the same id.
 * The store returns each id only once.
 */

#ifndef PRISM_CANDIDATE_STORE_H
#define PRISM_CANDIDATE_STORE_H

#include "algo/topk.h"
#include "core/memory.h"

typedef struct PrismCandidateStore PrismCandidateStore;

/* Return the tuples nearest first, and equal distances by id. */
#define PRISM_TAKE_SORTED 0x1

typedef struct PrismCandidateStoreOps
{
	/*
	 * Fill an empty store with candidates. The store borrows the array
	 * and may reorder it. The caller still owns the array, and must not
	 * change or free it before it has reset the store.
	 */
	void (*put)(
			PrismCandidateStore *store, PrismTuple *tuples, uint32_t ntuples);

	/*
	 * Remove the nearest candidates and return them, at most max_unique
	 * of them and each id once. An id that an earlier take returned does
	 * not come again. Sets *ntaken to 0 when the store has no more.
	 *
	 * Without PRISM_TAKE_SORTED the tuples come in no particular order,
	 * and an id with several candidates comes with any of them. That is
	 * cheaper, and enough for a caller that reranks the tuples. With it,
	 * the tuples are sorted and an id comes with its nearest candidate.
	 *
	 * The tuples are valid until the next call on the store.
	 */
	const PrismTuple *(*take_unique)(
			PrismCandidateStore *store,
			uint32_t			 max_unique,
			uint32_t			 flags,
			uint32_t			*ntaken);

	/* Empty the store and let go of the array it borrowed. */
	void (*reset)(PrismCandidateStore *store);
} PrismCandidateStoreOps;

/* The first member of every implementation's own struct. */
struct PrismCandidateStore
{
	const PrismCandidateStoreOps *ops;

	/*
	 * How many tuples the search considered, which can be more than it put
	 * here. The noisier the estimated distances are, the more there are.
	 */
	uint32_t nconsidered;
};

/* Make an empty store in memctx, which also owns the memory it needs. */
PrismCandidateStore *prism_candidate_store_create(VsMemCtx memctx);

static inline void
prism_candidate_store_put(
		PrismCandidateStore *store, PrismTuple *tuples, uint32_t ntuples)
{
	store->ops->put(store, tuples, ntuples);
}

static inline const PrismTuple *
prism_candidate_store_take_unique(
		PrismCandidateStore *store,
		uint32_t			 max_unique,
		uint32_t			 flags,
		uint32_t			*ntaken)
{
	return store->ops->take_unique(store, max_unique, flags, ntaken);
}

static inline void
prism_candidate_store_reset(PrismCandidateStore *store)
{
	store->ops->reset(store);
}

#endif /* PRISM_CANDIDATE_STORE_H */
