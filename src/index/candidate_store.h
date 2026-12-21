/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * candidate_store.h - Rows a scan holds until it needs them, nearest first
 *
 * A scan scores many more rows than it returns, and a store holds a set
 * of them while they wait. The scan takes rows out nearest first as it
 * needs some. A scan that is asked for more rows than its top-k can so
 * carry on without scoring anything again.
 *
 * A scan has more than one store, and each has a role.
 *
 * - The first tier holds the rows the scan has scored and not yet
 *   reranked, by approximate distance. A row can be scored more than once
 *   and then has several candidates here. The store deduplicates them when
 *   they are taken, so that the scan gets each row once.
 * - The queue holds the rows the scan has reranked and not yet returned,
 *   by exact distance. Its rows are unique already.
 *
 * What is in a store after a batch are the rows left over so far.
 *
 * The scan reaches a store through PrismCandidateStoreOps, so a build
 * can keep the rows where it suits it.
 */

#ifndef PRISM_CANDIDATE_STORE_H
#define PRISM_CANDIDATE_STORE_H

#include "algo/topk.h"
#include "core/idset.h"
#include "core/memory.h"

typedef struct PrismCandidateStore PrismCandidateStore;

typedef enum PrismStoreRole
{
	PRISM_STORE_FIRST_TIER,
	PRISM_STORE_QUEUE,
} PrismStoreRole;

/* How a take hands out rows. Without flags they come in no order. */
#define PRISM_TAKE_SORTED	 0x1 /* nearest first, equal distances by id */
#define PRISM_TAKE_WITH_TIES 0x2 /* also every row tied with the last */

/* At half load this limits the array store's id table to 256 KiB. */
#define PRISM_STORE_MAX_GIVEN 16384

typedef struct PrismCandidateStoreOps
{
	/*
	 * Give an empty first tier the candidates of a query. The store may
	 * keep the array and reorder it, so the caller leaves it alone and
	 * keeps it valid until the store is reset.
	 */
	void (*put)(
			PrismCandidateStore *store,
			VsTopKEntry			*candidates,
			uint32_t			 ncandidates);

	/*
	 * Remove the nearest rows by distance and return them deduplicated,
	 * at most max_unique of them. A row whose id was given before, in
	 * this call or an earlier one, is dropped. Finding max_unique rows
	 * can mean removing many more than that. None come back once the
	 * store is empty.
	 *
	 * With PRISM_TAKE_SORTED the rows come nearest first, and a row that
	 * has several candidates comes with its nearest. A caller that
	 * returns rows at their distance needs that. Without it they come in
	 * no order and a row comes with any of its candidates, which saves
	 * the sort for a caller that reranks them anyway.
	 *
	 * With PRISM_TAKE_WITH_TIES a sorted take also returns every row tied
	 * with its last, so more than max_unique can come back. Only the
	 * queue does that.
	 *
	 * The rows stay valid until the next call on the store.
	 */
	const VsTopKEntry *(*take_unique)(
			PrismCandidateStore *store,
			uint32_t			 max_unique,
			uint32_t			 flags,
			uint32_t			*ntaken);

	/*
	 * Make room after the rows a queue holds for n more, and return it.
	 * The caller fills in up to n rows and says how many with
	 * append_done. Rows taken earlier are no longer valid, and a take
	 * afterwards starts over on all the rows the store holds.
	 */
	VsTopKEntry *(*append_room)(PrismCandidateStore *store, uint32_t n);
	void (*append_done)(PrismCandidateStore *store, uint32_t n);

	/* How many rows the store holds, before deduplication. */
	uint32_t (*remaining)(const PrismCandidateStore *store);

	/* Empty the store of candidates. */
	void (*reset)(PrismCandidateStore *store);
} PrismCandidateStoreOps;

/* What every backend has. A backend puts this first in its own struct. */
struct PrismCandidateStore
{
	const PrismCandidateStoreOps *ops;
	PrismStoreRole				  role;

	/* Owns the id set */
	VsMemCtx memctx;

	/* Ids of the candidates given in this query */
	VsIdSet	 given;
	uint32_t ngiven;
	uint32_t given_nslots;
};

/*
 * Make an empty first tier, with the backend that suits the build. Its
 * memory belongs to memctx and goes when that does.
 *
 * `expect_duplicates` says whether the index replicates rows, so that
 * the same row is commonly stored twice. It only tunes how much the
 * store sorts. Duplicates are removed whatever it says.
 */
PrismCandidateStore *prism_candidate_store_create_first_tier(
		VsMemCtx memctx, bool expect_duplicates);

/*
 * Make an empty queue. It holds the rows given to it with append, and
 * hands out the nearest by exact distance, with equal distances by id.
 */
PrismCandidateStore *prism_candidate_store_create_queue(VsMemCtx memctx);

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
		uint32_t			 flags,
		uint32_t			*ntaken)
{
	return store->ops->take_unique(store, max_unique, flags, ntaken);
}

static inline VsTopKEntry *
prism_candidate_store_append_room(PrismCandidateStore *store, uint32_t n)
{
	return store->ops->append_room(store, n);
}

static inline void
prism_candidate_store_append_done(PrismCandidateStore *store, uint32_t n)
{
	store->ops->append_done(store, n);
}

static inline uint32_t
prism_candidate_store_remaining(const PrismCandidateStore *store)
{
	return store->ops->remaining(store);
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
		PrismStoreRole				  role,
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
