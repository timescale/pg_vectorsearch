/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * scan_stages.c - The stages that get rows to the executor
 */

#include <math.h>
#include <string.h>

#include "index/scan_stages.h"

/* Fewest and most rows a refill past the first takes from below */
#define PRISM_REFILL_MIN_ROWS 64
#define PRISM_REFILL_MAX_ROWS 4096

void
prism_stage_reset(PrismStage *stage)
{
	for (; stage != NULL; stage = stage->child)
		stage->ops->reset(stage);
}

/* ----------------------------------------------------------------
 * Source
 * ---------------------------------------------------------------- */

static const VsTopKEntry *
source_take(PrismStage *stage, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismSource		  *source = (PrismSource *)stage;
	const VsTopKEntry *rows =
			prism_candidate_store_take_unique(source->tier, n, flags, ntaken);

	source->rows_given += *ntaken;
	return *ntaken > 0 ? rows : NULL;
}

static void
source_reset(PrismStage *stage)
{
	PrismSource *source = (PrismSource *)stage;

	prism_candidate_store_reset(source->tier);
	source->rows_given = 0;
}

static const PrismStageOps source_ops = {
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
rerank_take(PrismStage *stage, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismRerank *rerank = (PrismRerank *)stage;
	uint32_t	 nrows;

	(void)flags;

	/* Rows that pass through keep the order they are needed in. Rows that
	 * are reranked are ordered again by the queue. */
	const VsTopKEntry *rows = prism_stage_take(
			stage->child,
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
rerank_reset(PrismStage *stage)
{
	PrismRerank *rerank = (PrismRerank *)stage;

	rerank->storage = NULL;
	rerank->query	= NULL;
}

static const PrismStageOps rerank_ops = {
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
			prism_stage_take(queue->base.child, max_rows, 0, &nrows);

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

/*
 * Bring in rows from below until the queue has n, or about a pool of
 * them. A pull fetches from the heap, so after the first one the
 * automatic pool takes a good number of rows at once, and more each time
 * while the scan keeps being pulled.
 *
 * A pull leaves out rows that are gone, or nearer than the last row
 * returned, so after the first batch it aims for room to spare. Before
 * it, only the rows missing are taken once the pool is in.
 */
static void
queue_fill(PrismQueue *queue, uint32_t n)
{
	bool	 later	= queue->pulled;
	bool	 more	= true;
	bool	 first	= true;
	uint32_t target = queue->pool > 0 ? queue->pool : UINT32_MAX;

	if (later && queue->pool > 0 && queue->pool < 2 * n)
		target = 2 * n;

	do
	{
		uint32_t nqueued = prism_candidate_store_remaining(queue->rows);

		if (nqueued >= target)
			break;

		uint32_t nrows = target - nqueued;

		if (queue->pool > 0 && nrows > queue->pool)
			nrows = queue->pool;
		if (!later && !first)
			nrows = n - nqueued;
		if (later && queue->refill_rows > 0)
		{
			if (nrows < queue->refill_next)
				nrows = queue->refill_next;
			if (queue->refill_next < PRISM_REFILL_MAX_ROWS)
				queue->refill_next *= 2;
		}

		more  = queue_pull(queue, nrows);
		first = false;
	} while (more && prism_candidate_store_remaining(queue->rows) < n);
}

static const VsTopKEntry *
queue_take(PrismStage *stage, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismQueue *queue = (PrismQueue *)stage;

	queue_fill(queue, n);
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
queue_reset(PrismStage *stage)
{
	PrismQueue *queue = (PrismQueue *)stage;

	prism_candidate_store_reset(queue->rows);
	queue->last_returned = -INFINITY;
	queue->pulled		 = false;
}

static const PrismStageOps queue_ops = {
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
batch_take(PrismStage *stage, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	PrismBatch		  *batch = (PrismBatch *)stage;
	const VsTopKEntry *rows	 = prism_stage_take(
			 stage->child, n, flags | PRISM_TAKE_SORTED, ntaken);

	/* The rows leave the queue, so the query may set their distances. No
	 * row has one to an undefined query, and the rows were ordered before
	 * it is set. */
	if (rows != NULL && batch->undefined)
		for (uint32_t i = 0; i < *ntaken; i++)
			((VsTopKEntry *)rows)[i].distance = NAN;
	return rows;
}

static void
batch_reset(PrismStage *stage)
{
	(void)stage;
}

static const PrismStageOps batch_ops = {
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
