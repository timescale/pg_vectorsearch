/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * scan_operators.c - The stages that get rows to the executor
 */

#include <math.h>
#include <string.h>

#include "index/scan_operators.h"

/* Fewest and most rows a refill past the first takes from below */
#define PRISM_REFILL_MIN_ROWS 64
#define PRISM_REFILL_MAX_ROWS 4096

void
prism_operator_reset(PrismOperator *op)
{
	for (; op != NULL; op = op->child)
		op->ops->reset(op);
}

/* ----------------------------------------------------------------
 * Source
 * ---------------------------------------------------------------- */

static const VsTopKEntry *
source_take(PrismOperator *op, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismSource		  *source = (PrismSource *)op;
	const VsTopKEntry *rows =
			prism_candidate_store_take_unique(source->tier, n, flags, ntaken);

	source->rows_given += *ntaken;
	return *ntaken > 0 ? rows : NULL;
}

static void
source_reset(PrismOperator *op)
{
	PrismSource *source = (PrismSource *)op;

	prism_candidate_store_reset(source->tier);
	source->rows_given = 0;
}

static const PrismOperatorOps source_ops = {
		.take  = source_take,
		.reset = source_reset,
};

void
prism_source_init(PrismSource *source, VsMemCtx memctx, bool expect_duplicates)
{
	memset(source, 0, sizeof(*source));
	source->base.ops  = &source_ops;
	source->base.name = "source";
	source->tier =
			prism_candidate_store_create_first_tier(memctx, expect_duplicates);
}

void
prism_source_put(PrismSource *source, VsTopKEntry *rows, uint32_t nrows)
{
	prism_candidate_store_put(source->tier, rows, nrows);
}

/* ----------------------------------------------------------------
 * Rerank
 * ---------------------------------------------------------------- */

static const VsTopKEntry *
rerank_take(PrismOperator *op, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismRerank *rerank = (PrismRerank *)op;
	uint32_t	 nrows;

	(void)flags;

	/* Rows that pass through keep the order they are needed in. Rows that
	 * are reranked are ordered again by the queue. */
	const VsTopKEntry *rows = prism_operator_take(
			op->child,
			n,
			rerank->storage != NULL ? 0 : PRISM_TAKE_SORTED,
			&nrows);

	if (rows == NULL || rerank->storage == NULL)
	{
		*ntaken = nrows;
		return rows;
	}

	rerank->scored = vs_array_reserve(
			rerank->memctx,
			rerank->scored,
			&rerank->scored_capacity,
			nrows,
			sizeof(VsTopKEntry));

	/* A single pull can skip many batches. Release detoasted vectors and
	 * other storage scratch after each call. */
	VsMemCtx caller = vs_memctx_switch(rerank->scratch);

	*ntaken = vs_storage_rerank(
			rerank->storage,
			rerank->query,
			rerank->dim,
			rows,
			nrows,
			rerank->scored);
	vs_memctx_switch(caller);
	vs_memctx_reset(rerank->scratch);
	return rerank->scored;
}

static void
rerank_reset(PrismOperator *op)
{
	PrismRerank *rerank = (PrismRerank *)op;

	rerank->storage = NULL;
	rerank->query	= NULL;
}

static const PrismOperatorOps rerank_ops = {
		.take  = rerank_take,
		.reset = rerank_reset,
};

void
prism_rerank_init(PrismRerank *rerank, VsMemCtx memctx)
{
	memset(rerank, 0, sizeof(*rerank));
	rerank->base.ops  = &rerank_ops;
	rerank->base.name = "rerank";
	rerank->memctx	  = memctx;
	rerank->scratch	  = vs_memctx_create(memctx, "prism rerank");
}

void
prism_rerank_begin(
		PrismRerank *rerank,
		VsStorage	*storage,
		const float *query,
		Dimension	 dim)
{
	rerank->storage = storage;
	rerank->query	= query;
	rerank->dim		= dim;
}

/* ----------------------------------------------------------------
 * Queue
 * ---------------------------------------------------------------- */

/*
 * Take up to max_rows from below and add them to the queue, leaving out
 * the ones that cannot be ordered, and the ones nearer than the last row
 * returned. Returns false when there was nothing left below.
 */
static bool
queue_pull(PrismQueue *queue, uint32_t max_rows)
{
	uint32_t		   nrows;
	const VsTopKEntry *rows =
			prism_operator_take(queue->base.child, max_rows, 0, &nrows);

	if (rows == NULL)
		return false;

	VsTopKEntry *room = prism_candidate_store_append_room(queue->rows, nrows);
	uint32_t	 kept = 0;

	for (uint32_t i = 0; i < nrows; i++)
	{
		/* A row without a distance cannot be ordered. */
		if (isnan(rows[i].distance) || rows[i].distance < queue->last_returned)
			continue;
		room[kept++] = rows[i];
	}
	prism_candidate_store_append_done(queue->rows, kept);
	return true;
}

/* The first pull brings in the pool, and then enough for n rows. */
static void
queue_fill_first(PrismQueue *queue, uint32_t n)
{
	bool more = queue_pull(queue, queue->pool > 0 ? queue->pool : UINT32_MAX);

	/* A pull leaves out rows that are gone, so more are taken until there
	 * are n rows or nothing is left. */
	while (more && prism_candidate_store_remaining(queue->rows) < n)
		more = queue_pull(
				queue, n - prism_candidate_store_remaining(queue->rows));
}

/*
 * A later pull tops the queue up to about a pool of rows. A pull fetches
 * from the heap, so with the automatic pool it takes a good number of rows
 * at once, and more each time while the scan keeps being pulled.
 */
static void
queue_fill_again(PrismQueue *queue, uint32_t n)
{
	bool more = true;

	/* A pull can be invisible or below the last distance. Leave room for
	 * a full pull even when only a few rows are missing. */
	uint32_t target = queue->pool;
	if (target > 0 && target - n < n)
		target = 2 * n;

	do
	{
		uint32_t nqueued = prism_candidate_store_remaining(queue->rows);

		if (nqueued >= target)
			break;

		uint32_t nrows = target - nqueued;
		if (nrows > queue->pool)
			nrows = queue->pool;

		if (queue->refill_rows > 0)
		{
			if (nrows < queue->refill_next)
				nrows = queue->refill_next;
			if (queue->refill_next < PRISM_REFILL_MAX_ROWS)
				queue->refill_next *= 2;
		}

		more = queue_pull(queue, nrows);
	} while (more && prism_candidate_store_remaining(queue->rows) < n);
}

static const VsTopKEntry *
queue_take(PrismOperator *op, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismQueue *queue = (PrismQueue *)op;

	if (!queue->pulled)
		queue_fill_first(queue, n);
	else
		queue_fill_again(queue, n);
	queue->pulled = true;

	const VsTopKEntry *rows =
			prism_candidate_store_take_unique(queue->rows, n, flags, ntaken);

	if (*ntaken == 0)
		return NULL;
	if (queue->drop_late)
		queue->last_returned = rows[*ntaken - 1].distance;
	return rows;
}

static void
queue_reset(PrismOperator *op)
{
	PrismQueue *queue = (PrismQueue *)op;

	prism_candidate_store_reset(queue->rows);
	queue->last_returned = -INFINITY;
	queue->pulled		 = false;
}

static const PrismOperatorOps queue_ops = {
		.take  = queue_take,
		.reset = queue_reset,
};

void
prism_queue_init(PrismQueue *queue, VsMemCtx memctx)
{
	memset(queue, 0, sizeof(*queue));
	queue->base.ops		 = &queue_ops;
	queue->base.name	 = "queue";
	queue->rows			 = prism_candidate_store_create_queue(memctx);
	queue->last_returned = -INFINITY;
}

void
prism_queue_begin(
		PrismQueue *queue, uint32_t pool, bool grow_refills, bool drop_late)
{
	queue->pool			 = pool;
	queue->refill_rows	 = grow_refills ? PRISM_REFILL_MIN_ROWS : 0;
	queue->refill_next	 = queue->refill_rows;
	queue->drop_late	 = drop_late;
	queue->last_returned = -INFINITY;
	queue->pulled		 = false;
}

/* ----------------------------------------------------------------
 * Batch
 * ---------------------------------------------------------------- */

static const VsTopKEntry *
batch_take(PrismOperator *op, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismBatch		  *batch = (PrismBatch *)op;
	const VsTopKEntry *rows	 = prism_operator_take(
			 op->child, n, flags | PRISM_TAKE_SORTED, ntaken);

	/* The rows leave the queue, so the query may set their distances. No
	 * row has one to an undefined query, and the rows were ordered before
	 * it is set. */
	if (rows != NULL && batch->undefined)
		for (uint32_t i = 0; i < *ntaken; i++)
			((VsTopKEntry *)rows)[i].distance = NAN;
	return rows;
}

static void
batch_reset(PrismOperator *op)
{
	(void)op;
}

static const PrismOperatorOps batch_ops = {
		.take  = batch_take,
		.reset = batch_reset,
};

void
prism_batch_init(PrismBatch *batch)
{
	memset(batch, 0, sizeof(*batch));
	batch->base.ops	 = &batch_ops;
	batch->base.name = "batch";
}
