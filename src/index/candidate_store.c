/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * candidate_store.c - Scored candidates a scan has not reranked yet
 */

#include <string.h>

#include "index/candidate_store.h"

void
prism_candidate_store_init(
		PrismCandidateStore			 *store,
		const PrismCandidateStoreOps *ops,
		VsMemCtx					  memctx)
{
	store->ops	  = ops;
	store->memctx = memctx;
}

void
prism_candidate_store_reserve_given(PrismCandidateStore *store, uint32_t nids)
{
	uint32_t nslots = vs_idset_slots_for(store->ngiven + nids);

	if (nslots <= store->given_nslots)
		return;

	VsIdSet	  old  = store->given;
	uint32_t  nold = store->given_nslots;
	uint64_t *slots =
			vs_memctx_alloc(store->memctx, (size_t)nslots * sizeof(uint64_t));

	vs_idset_init_slots(&store->given, slots, nslots);
	store->given_nslots = nslots;

	if (nold == 0)
		return;

	store->given.has_zero = old.has_zero;
	for (uint32_t i = 0; i < nold; i++)
		if (old.slots[i] != 0)
			vs_idset_test_add(&store->given, old.slots[i]);
	vs_free(old.slots);
}

void
prism_candidate_store_reset(PrismCandidateStore *store)
{
	store->ops->reset(store);

	if (store->ngiven > 0)
		vs_idset_init_slots(
				&store->given, store->given.slots, store->given_nslots);
	store->ngiven = 0;
}

/*
 * An array-based implementation of the candidate store, which holds
 * scored vectors and, after each batch, the leftovers that were deemed
 * to be outside the top-k. It works on the array it is given and copies
 * nothing. The nearest candidates are selected a run at a time, as far
 * as the takes reach, and each run is twice as long as the one before so
 * that taking every candidate passes over the array only a few times.
 */
#define ARRAY_STORE_MAX_ENDS 34

typedef struct ArrayCandidateStore
{
	PrismCandidateStore base;

	VsTopKEntry *candidates;
	uint32_t	 ncandidates;
	/* Candidates before this one have been taken or were duplicates */
	uint32_t next;
	/*
	 * Ends of the stretches that have been selected, the innermost last.
	 * The candidates from next up to an end are all nearer than those
	 * from that end on.
	 */
	uint32_t ends[ARRAY_STORE_MAX_ENDS];
	uint32_t nends;
	/* Length of the run that was sorted last */
	uint32_t last_run;
	/* The index replicates rows, so runs are sorted with a margin */
	bool expect_duplicates;
} ArrayCandidateStore;

static void
array_put(
		PrismCandidateStore *base,
		VsTopKEntry			*candidates,
		uint32_t			 ncandidates)
{
	ArrayCandidateStore *store = (ArrayCandidateStore *)base;

	store->candidates  = candidates;
	store->ncandidates = ncandidates;
	store->next		   = 0;
	store->nends	   = 0;
	store->last_run	   = 0;
}

/*
 * Length of a run to find `want_unique` unique candidates in. When the
 * index replicates rows, a run holds a tenth more than that. Few
 * candidates are a second copy of a row, so this margin usually makes
 * one run enough for a take.
 */
static inline uint32_t
run_length_for(const ArrayCandidateStore *store, uint32_t want_unique)
{
	uint32_t nrest = store->ncandidates - store->next;

	if (want_unique >= nrest)
		return nrest;

	uint32_t run = want_unique;

	if (store->expect_duplicates)
		run += (want_unique + 9) / 10;

	return run < nrest ? run : nrest;
}

/*
 * Select the next run, the nearest of the candidates that are left.
 *
 * The first run of a take is at least twice as long as the run before,
 * so a scan that takes everything in small batches passes over the rest
 * a few times and not once for each batch. A take that finds too few
 * unique candidates in its run selects another that is only as long as
 * what is missing.
 */
static void
select_next_run(ArrayCandidateStore *store, uint32_t want_unique, bool first)
{
	uint32_t nrest = store->ncandidates - store->next;
	uint32_t run   = run_length_for(store, want_unique);

	if (first && run < nrest / 2 && run < store->last_run * 2)
		run = store->last_run * 2;
	if (run > nrest)
		run = nrest;

	vs_topk_entries_select_nearest(
			store->candidates + store->next, nrest, run);
	store->ends[store->nends++] = store->next + run;
	store->last_run				= run;
}

/*
 * Take the nearest candidates that are left and deduplicate them, until
 * max_unique are found or none are left. A candidate whose id was
 * already given is dropped.
 *
 * Returns a pointer into the store's own array and sets *ntaken to the
 * number of candidates there. Nothing is allocated or copied out. The
 * caller must not free them, and they are valid until the next call on
 * the store.
 *
 * The candidates are selected and not sorted, unless `ordered` asks for
 * it. Selecting moves the nearest to the front without putting them in
 * order, which is all a caller needs that reranks them.
 */
static const VsTopKEntry *
array_take_unique(
		PrismCandidateStore *base,
		uint32_t			 max_unique,
		bool				 ordered,
		uint32_t			*ntaken)
{
	ArrayCandidateStore *store	   = (ArrayCandidateStore *)base;
	VsTopKEntry			*taken	   = store->candidates + store->next;
	uint32_t			 n		   = 0;
	bool				 first_run = true;

	uint32_t nrest = store->ncandidates - store->next;

	/* This call gives no more ids than it may take or the store has. */
	prism_candidate_store_reserve_given(
			base, max_unique < nrest ? max_unique : nrest);

	/* Taken candidates are packed at the front as duplicates are skipped. */
	while (n < max_unique && store->next < store->ncandidates)
	{
		if (store->nends > 0 && store->ends[store->nends - 1] == store->next)
		{
			store->nends--;
			continue;
		}
		if (store->nends == 0)
		{
			select_next_run(store, max_unique - n, first_run);
			first_run = false;
		}

		VsTopKEntry *rest  = store->candidates + store->next;
		uint32_t	 avail = store->ends[store->nends - 1] - store->next;
		uint32_t	 need  = max_unique - n;

		/* Narrow a stretch much longer than the take by halves. */
		while (need < avail / 2 && store->nends < ARRAY_STORE_MAX_ENDS)
		{
			vs_topk_entries_select_nearest(rest, avail, avail / 2);
			avail /= 2;
			store->ends[store->nends++] = store->next + avail;
		}
		if (need < avail)
		{
			vs_topk_entries_select_nearest(rest, avail, need);
			avail = need;
		}

		if (ordered)
			vs_topk_entries_sort_nearest(rest, avail, avail);

		for (uint32_t i = 0; i < avail; i++)
		{
			const VsTopKEntry *cand = &store->candidates[store->next++];

			if (prism_candidate_store_mark_given(base, cand->id))
				taken[n++] = *cand;
		}
	}

	*ntaken = n;
	return taken;
}

static void
array_reset(PrismCandidateStore *base)
{
	array_put(base, NULL, 0);
}

static const PrismCandidateStoreOps array_store_ops = {
		.put		 = array_put,
		.take_unique = array_take_unique,
		.reset		 = array_reset,
};

PrismCandidateStore *
prism_candidate_store_create_array(VsMemCtx memctx, bool expect_duplicates)
{
	ArrayCandidateStore *store =
			vs_memctx_alloc0(memctx, sizeof(ArrayCandidateStore));

	prism_candidate_store_init(&store->base, &array_store_ops, memctx);
	store->expect_duplicates = expect_duplicates;
	return &store->base;
}

PrismCandidateStore *
prism_candidate_store_create(VsMemCtx memctx, bool expect_duplicates)
{
	return prism_candidate_store_create_array(memctx, expect_duplicates);
}
