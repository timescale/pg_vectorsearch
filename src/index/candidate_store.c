/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * candidate_store.c - Scored candidates a scan has not reranked yet
 */

#include <assert.h>
#include <stdlib.h>
#include <string.h>

#include "index/candidate_store.h"

void
prism_candidate_store_init(
		PrismCandidateStore			 *store,
		const PrismCandidateStoreOps *ops,
		PrismStoreRole				  role,
		VsMemCtx					  memctx)
{
	store->ops	  = ops;
	store->role	  = role;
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
 * An array-based implementation of the candidate store. A first tier
 * works on the array it is given and copies nothing. A queue owns its
 * array and grows it as rows are appended. The nearest rows are selected
 * a run at a time, as far as the takes reach, and each run is twice as
 * long as the one before so that taking every row passes over the array
 * only a few times.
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
	/* Length of the last selection over the entire remaining array */
	uint32_t last_run;
	/* Takes that have given rows since the store was filled */
	uint32_t ntakes;
	/* Rows appended since the last run was selected, once takes began */
	uint32_t appended;
	/* The index replicates rows, so runs are selected with a margin */
	bool expect_duplicates;
	/* The rows left are unique, so a take does not check. A queue's are. */
	bool deduplicated;
	/* How many rows the array has room for, when the store owns it */
	uint32_t capacity;
} ArrayCandidateStore;

static void
array_put(
		PrismCandidateStore *base,
		VsTopKEntry			*candidates,
		uint32_t			 ncandidates)
{
	ArrayCandidateStore *store = (ArrayCandidateStore *)base;

	assert(base->role == PRISM_STORE_FIRST_TIER);
	store->candidates	= candidates;
	store->ncandidates	= ncandidates;
	store->next			= 0;
	store->nends		= 0;
	store->last_run		= 0;
	store->ntakes		= 0;
	store->appended		= 0;
	store->deduplicated = false;
}

/*
 * Select the want nearest of n rows to the front. A queue settles the
 * rows tied at the cut by id, so that its rows come out by distance and
 * then id however many takes it takes to hand them all out.
 */
static inline void
select_nearest(
		const ArrayCandidateStore *store,
		VsTopKEntry				  *rows,
		uint32_t				   n,
		uint32_t				   want)
{
	if (store->base.role == PRISM_STORE_QUEUE)
		vs_topk_entries_select_nearest_by_id(rows, n, want);
	else
		vs_topk_entries_select_nearest(rows, n, want);
}

static int
cmp_id_then_distance(const void *a, const void *b)
{
	const VsTopKEntry *x = a;
	const VsTopKEntry *y = b;

	if (x->id != y->id)
		return x->id < y->id ? -1 : 1;
	return (x->distance > y->distance) - (x->distance < y->distance);
}

/* Once the id set reaches its budget, compact the remaining candidates
 * in place. Keep the best estimate of each id that hasn't been given. */
static void
deduplicate_remaining(ArrayCandidateStore *store)
{
	PrismCandidateStore *base = &store->base;
	VsTopKEntry			*rest = store->candidates + store->next;
	uint32_t			 n	  = store->ncandidates - store->next;
	uint32_t			 out  = 0;

	qsort(rest, n, sizeof(*rest), cmp_id_then_distance);
	for (uint32_t i = 0; i < n; i++)
	{
		uint64_t id = rest[i].id;

		if (i > 0 && rest[i - 1].id == id)
			continue;
		if (base->ngiven && vs_idset_contains(&base->given, id))
			continue;
		rest[out++] = rest[i];
	}
	store->ncandidates	= store->next + out;
	store->nends		= 0;
	store->deduplicated = true;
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

	if (store->expect_duplicates && !store->deduplicated)
		run += (want_unique + 9) / 10;

	return run < nrest ? run : nrest;
}

/*
 * Select the next run, the nearest of the candidates that are left.
 *
 * The first take of a store selects only what it is short of, which is
 * all a query needs that ends with its first batch. After that every run
 * is at least twice as long as the one before, a top-up of a take that
 * found replicas included, so that a scan taking everything in small
 * batches passes over the rest a few times and not once for each. After
 * rows are appended the run covers them, so that the takes that follow
 * work inside it.
 */
static void
select_next_run(ArrayCandidateStore *store, uint32_t want_unique)
{
	uint32_t nrest = store->ncandidates - store->next;
	uint32_t run   = run_length_for(store, want_unique);

	if (store->ntakes > 0)
	{
		if (store->last_run >= nrest / 2)
			run = nrest;
		else if (run < store->last_run * 2)
			run = store->last_run * 2;
		if (run < store->appended)
			run = store->appended;
	}
	store->appended = 0;
	if (run > nrest)
		run = nrest;

	select_nearest(store, store->candidates + store->next, nrest, run);
	store->ends[store->nends++] = store->next + run;
	store->last_run				= run;
}

/*
 * Take the rows tied with the last of the n taken, which are among the
 * rows that are left, and put the tied run in id order. Returns how many
 * it added. Rows are moved out of order, so the selection starts over.
 */
static uint32_t
take_ties(ArrayCandidateStore *store, VsTopKEntry *taken, uint32_t n)
{
	Distance last  = taken[n - 1].distance;
	uint32_t added = 0;

	assert(store->deduplicated);
	for (uint32_t i = store->next; i < store->ncandidates; i++)
	{
		if (store->candidates[i].distance != last)
			continue;

		VsTopKEntry tied = store->candidates[i];

		store->candidates[i]			 = store->candidates[store->next];
		store->candidates[store->next++] = tied;
		added++;
	}
	if (added == 0)
		return 0;

	uint32_t run = n - 1;

	while (run > 0 && taken[run - 1].distance == last)
		run--;
	vs_topk_entries_sort_nearest(
			taken + run, n + added - run, n + added - run);

	store->nends	= 0;
	store->last_run = 0;
	return added;
}

/*
 * Take the nearest rows that are left and deduplicate them, until
 * max_unique are found or none are left. A row whose id was already given
 * is dropped.
 *
 * Returns a pointer into the store's own array and sets *ntaken to the
 * number of rows there. No array is copied out. The caller must not free
 * them, and they are valid until the next call on the store.
 *
 * The rows are selected and not sorted, unless PRISM_TAKE_SORTED asks for
 * it. Selecting moves the nearest to the front without putting them in
 * order, which is all a caller needs that reranks them.
 */
static const VsTopKEntry *
array_take_unique(
		PrismCandidateStore *base,
		uint32_t			 max_unique,
		uint32_t			 flags,
		uint32_t			*ntaken)
{
	ArrayCandidateStore *store	 = (ArrayCandidateStore *)base;
	bool				 ordered = (flags & PRISM_TAKE_SORTED) != 0;
	VsTopKEntry			*taken;
	uint32_t			 n = 0;

	uint32_t nrest = store->ncandidates - store->next;

	if (nrest == 0 || max_unique == 0)
	{
		*ntaken = 0;
		return NULL;
	}
	taken = store->candidates + store->next;
	if (!store->deduplicated)
	{
		uint32_t need = max_unique < nrest ? max_unique : nrest;

		if (need > PRISM_STORE_MAX_GIVEN - base->ngiven)
			deduplicate_remaining(store);
		else
			prism_candidate_store_reserve_given(base, need);
	}

	/* Taken candidates are packed at the front as duplicates are skipped. */
	while (n < max_unique && store->next < store->ncandidates)
	{
		if (store->nends > 0 && store->ends[store->nends - 1] == store->next)
		{
			store->nends--;
			continue;
		}
		if (store->nends == 0)
			select_next_run(store, max_unique - n);

		VsTopKEntry *rest  = store->candidates + store->next;
		uint32_t	 avail = store->ends[store->nends - 1] - store->next;
		uint32_t	 need  = max_unique - n;

		/* Narrow a stretch much longer than the take by halves. */
		while (need < avail / 2 && store->nends < ARRAY_STORE_MAX_ENDS)
		{
			select_nearest(store, rest, avail, avail / 2);
			avail /= 2;
			store->ends[store->nends++] = store->next + avail;
		}
		if (need < avail)
		{
			select_nearest(store, rest, avail, need);
			avail = need;
		}

		if (ordered)
			vs_topk_entries_sort_nearest(rest, avail, avail);
		if (store->deduplicated)
		{
			store->next += avail;
			n += avail;
			continue;
		}

		for (uint32_t i = 0; i < avail; i++)
		{
			const VsTopKEntry *cand = &store->candidates[store->next++];

			if (prism_candidate_store_mark_given(base, cand->id))
				taken[n++] = *cand;
		}
	}

	if ((flags & PRISM_TAKE_WITH_TIES) && ordered && n > 0)
		n += take_ties(store, taken, n);

	if (n > 0)
		store->ntakes++;
	*ntaken = n;
	return taken;
}

static VsTopKEntry *
array_append_room(PrismCandidateStore *base, uint32_t n)
{
	ArrayCandidateStore *store = (ArrayCandidateStore *)base;

	assert(base->role == PRISM_STORE_QUEUE);

	/* Rows already taken are no longer needed. Drop them to make room. */
	uint32_t nrest = store->ncandidates - store->next;

	if (store->next > 0 && store->next >= nrest)
	{
		memmove(store->candidates,
				store->candidates + store->next,
				(size_t)nrest * sizeof(VsTopKEntry));
		store->ncandidates = nrest;
		store->next		   = 0;
	}

	/* New rows can be nearer than the stretches already selected. */
	store->nends	= 0;
	store->last_run = 0;

	store->candidates = vs_array_reserve(
			base->memctx,
			store->candidates,
			&store->capacity,
			store->ncandidates + n,
			sizeof(VsTopKEntry));
	return store->candidates + store->ncandidates;
}

static void
array_append_done(PrismCandidateStore *base, uint32_t n)
{
	ArrayCandidateStore *store = (ArrayCandidateStore *)base;

	store->ncandidates += n;
	if (store->ntakes > 0)
		store->appended += n;
}

static uint32_t
array_remaining(const PrismCandidateStore *base)
{
	const ArrayCandidateStore *store = (const ArrayCandidateStore *)base;

	return store->ncandidates - store->next;
}

static void
array_reset(PrismCandidateStore *base)
{
	ArrayCandidateStore *store = (ArrayCandidateStore *)base;

	if (base->role == PRISM_STORE_FIRST_TIER)
	{
		array_put(base, NULL, 0);
		return;
	}

	/* The queue keeps its array for the next query. */
	store->ncandidates = 0;
	store->next		   = 0;
	store->nends	   = 0;
	store->last_run	   = 0;
	store->ntakes	   = 0;
	store->appended	   = 0;
}

static const PrismCandidateStoreOps array_store_ops = {
		.put		 = array_put,
		.take_unique = array_take_unique,
		.append_room = array_append_room,
		.append_done = array_append_done,
		.remaining	 = array_remaining,
		.reset		 = array_reset,
};

static ArrayCandidateStore *
array_store_create(VsMemCtx memctx, PrismStoreRole role)
{
	ArrayCandidateStore *store =
			vs_memctx_alloc0(memctx, sizeof(ArrayCandidateStore));

	prism_candidate_store_init(&store->base, &array_store_ops, role, memctx);
	return store;
}

PrismCandidateStore *
prism_candidate_store_create_first_tier(
		VsMemCtx memctx, bool expect_duplicates)
{
	ArrayCandidateStore *store =
			array_store_create(memctx, PRISM_STORE_FIRST_TIER);

	store->expect_duplicates = expect_duplicates;
	return &store->base;
}

PrismCandidateStore *
prism_candidate_store_create_queue(VsMemCtx memctx)
{
	ArrayCandidateStore *store = array_store_create(memctx, PRISM_STORE_QUEUE);

	store->deduplicated = true;
	return &store->base;
}
