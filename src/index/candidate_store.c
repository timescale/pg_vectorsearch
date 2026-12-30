/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * candidate_store.c - A candidate store that works in place on an array
 */

#include <assert.h>

#include "core/idset.h"
#include "index/candidate_store.h"

typedef struct ArrayCandidateStore
{
	PrismCandidateStore base;
	VsMemCtx			memctx;

	/* The borrowed array. Tuples before next have been taken. */
	PrismTuple *tuples;
	uint32_t	ntuples;
	uint32_t	next;

	/*
	 * The ids returned so far, to recognize duplicates. This is a hash
	 * table that uses the first nslots of the allocated slots. The memory
	 * is kept from one query to the next, but each query uses and clears
	 * only as many slots as it needs.
	 */
	VsIdSet	  returned;
	uint64_t *slots;
	uint32_t  nallocated;
	uint32_t  nslots;
	uint32_t  nreturned;
} ArrayCandidateStore;

static void
array_put(PrismCandidateStore *base, PrismTuple *tuples, uint32_t ntuples)
{
	ArrayCandidateStore *store = (ArrayCandidateStore *)base;

	assert(store->tuples == NULL && store->nreturned == 0);
	store->tuples  = tuples;
	store->ntuples = ntuples;
}

/* Make room in the hash table for n more ids. */
static void
reserve_ids(ArrayCandidateStore *store, uint32_t n)
{
	uint32_t nslots = vs_idset_slots_for(store->nreturned + n);

	if (nslots <= store->nslots)
		return;

	if (nslots > store->nallocated)
	{
		if (store->slots != NULL)
			vs_free(store->slots);
		store->slots = vs_memctx_alloc(
				store->memctx, (size_t)nslots * sizeof(uint64_t));
		store->nallocated = nslots;
	}
	store->nslots = nslots;
	vs_idset_init_slots(&store->returned, store->slots, nslots);

	/* Every tuple before next was returned or has an id that was. */
	for (uint32_t i = 0; i < store->next; i++)
		(void)vs_idset_test_add(&store->returned, store->tuples[i].id);
}

/*
 * Go through the next n tuples and add those with a new id to the ntaken
 * tuples in taken, until there are max of them. Returns the new count.
 */
static uint32_t
take_new_ids(
		ArrayCandidateStore *store,
		uint32_t			 n,
		PrismTuple			*taken,
		uint32_t			 ntaken,
		uint32_t			 max)
{
	for (uint32_t i = 0; i < n && ntaken < max; i++)
	{
		const PrismTuple *tuple = &store->tuples[store->next++];

		if (!vs_idset_test_add(&store->returned, tuple->id))
			continue;
		store->nreturned++;
		taken[ntaken++] = *tuple;
	}
	return ntaken;
}

/*
 * The nearest tuples are moved to the front of the array and packed there
 * as duplicates are skipped, so nothing is copied out.
 *
 * Every duplicate that is skipped has to be replaced by the next nearest
 * tuple. Each selection therefore picks some spare tuples too. If they run
 * out, another selection follows with twice as many, so that an array full
 * of duplicates takes only a few selections.
 */
static const PrismTuple *
array_take_unique(
		PrismCandidateStore *base,
		uint32_t			 max_unique,
		uint32_t			 flags,
		uint32_t			*ntaken)
{
	ArrayCandidateStore *store	= (ArrayCandidateStore *)base;
	uint32_t			 nleft	= store->ntuples - store->next;
	uint32_t			 max	= max_unique < nleft ? max_unique : nleft;
	PrismTuple			*taken	= store->tuples + store->next;
	uint32_t			 n		= 0;
	uint32_t			 nspare = max / 8 + 1;

	*ntaken = 0;
	if (max == 0)
		return NULL;
	reserve_ids(store, max);

	while (n < max && store->next < store->ntuples)
	{
		PrismTuple *rest = store->tuples + store->next;

		nleft = store->ntuples - store->next;

		uint32_t need	   = max - n < nleft ? max - n : nleft;
		uint32_t nselected = nleft - need > nspare ? need + nspare : nleft;

		if (flags & PRISM_TAKE_SORTED)
		{
			vs_topk_tuples_sort_nearest(rest, nleft, nselected);
			n = take_new_ids(store, nselected, taken, n, max);
		}
		else
		{
			/* Only spare tuples that are needed have to be in order. */
			vs_topk_tuples_select_nearest(rest, nleft, nselected);
			vs_topk_tuples_select_nearest(rest, nselected, need);
			n = take_new_ids(store, need, taken, n, max);
			if (n < max && nselected > need)
			{
				uint32_t nrest = nselected - need;

				vs_topk_tuples_sort_nearest(rest + need, nrest, nrest);
				n = take_new_ids(store, nrest, taken, n, max);
			}
		}
		nspare *= 2;
	}

	*ntaken = n;
	return taken;
}

static void
array_reset(PrismCandidateStore *base)
{
	ArrayCandidateStore *store = (ArrayCandidateStore *)base;

	base->nconsidered = 0;
	store->tuples	  = NULL;
	store->ntuples	  = 0;
	store->next		  = 0;
	store->nslots	  = 0;
	store->nreturned  = 0;
}

static const PrismCandidateStoreOps array_store_ops = {
		.put		 = array_put,
		.take_unique = array_take_unique,
		.reset		 = array_reset,
};

PrismCandidateStore *
prism_candidate_store_create(VsMemCtx memctx)
{
	ArrayCandidateStore *store =
			vs_memctx_alloc0(memctx, sizeof(ArrayCandidateStore));

	store->base.ops = &array_store_ops;
	store->memctx	= memctx;
	return &store->base;
}
