/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * scan_operators.h - The stages that get rows to the executor
 *
 * A scan hands out its rows by pulling them through a chain of
 * operators. Each operator has a take that gives rows to the one above
 * it, and gets them by taking from its child.
 *
 *   batch -> queue -> rerank -> source
 *
 * - The source gives the rows the scan scored, by approximate distance,
 *   without duplicates.
 * - The rerank scores them exactly. It can be turned off, and then rows
 *   pass through at their approximate distance.
 * - The queue holds the reranked rows the scan has not returned. When it
 *   is short it takes more from below, and gives out its nearest.
 * - The batch is what the executor pulls from, for a batch of rows.
 *
 * A pull that finds the queue empty travels all the way down. The first
 * pull of a scan is only the one that goes furthest.
 */

#ifndef PRISM_SCAN_OPERATORS_H
#define PRISM_SCAN_OPERATORS_H

#include "algo/topk.h"
#include "core/memory.h"
#include "index/candidate_store.h"
#include "index/storage.h"

typedef struct PrismOperator PrismOperator;

typedef struct PrismOperatorOps
{
	/*
	 * Give up to n rows. NULL means the operator has no rows left. Any
	 * other result is the rows, which may be none when every row taken
	 * from below was left out, valid until the next take on this
	 * operator or the ones below it. flags are those of
	 * PrismCandidateStore.
	 */
	const VsTopKEntry *(*take)(
			PrismOperator *op, uint32_t n, uint32_t flags, uint32_t *ntaken);

	/* Forget the rows and the position of the scan in them. */
	void (*reset)(PrismOperator *op);
} PrismOperatorOps;

struct PrismOperator
{
	const PrismOperatorOps *ops;
	const char			   *name;
	PrismOperator		   *child;
};

/* Make child the operator that op takes its rows from. */
static inline void
prism_operator_add_child(PrismOperator *op, PrismOperator *child)
{
	op->child = child;
}

static inline const VsTopKEntry *
prism_operator_take(
		PrismOperator *op, uint32_t n, uint32_t flags, uint32_t *ntaken)
{
	return op->ops->take(op, n, flags, ntaken);
}

/* Reset the operator and then the ones below it. */
void prism_operator_reset(PrismOperator *op);

/* ----------------------------------------------------------------
 * Source
 * ---------------------------------------------------------------- */

typedef struct PrismSource
{
	PrismOperator		 base;
	PrismCandidateStore *tier;
	/* Rows given since the scan began */
	uint64_t rows_given;
} PrismSource;

void prism_source_init(
		PrismSource *source, VsMemCtx memctx, bool expect_duplicates);

/* Give the source the scored rows of a query, and keep them valid. */
void prism_source_put(PrismSource *source, VsTopKEntry *rows, uint32_t nrows);

/* ----------------------------------------------------------------
 * Rerank
 * ---------------------------------------------------------------- */

typedef struct PrismRerank
{
	PrismOperator base;

	/* Without storage or a query to compare to, rows pass through */
	VsStorage	*storage;
	const float *query;
	Dimension	 dim;

	/* Reset after each storage call, for what the rerank fetches */
	VsMemCtx scratch;

	VsMemCtx	 memctx;
	VsTopKEntry *scored;
	uint32_t	 scored_capacity;
} PrismRerank;

void prism_rerank_init(PrismRerank *rerank, VsMemCtx memctx);

/* Rerank the rows of the query, or pass them through when storage is NULL. */
void prism_rerank_begin(
		PrismRerank *rerank,
		VsStorage	*storage,
		const float *query,
		Dimension	 dim);

/* ----------------------------------------------------------------
 * Queue
 * ---------------------------------------------------------------- */

typedef struct PrismQueue
{
	PrismOperator		 base;
	PrismCandidateStore *rows;

	/* Rows a fill brings in on the first pull. 0 is all of them. */
	uint32_t pool;
	/* Fewest rows a later fill takes from below, and doubles up to a
	 * limit as the scan goes on. 0 when the pool was set by the user. */
	uint32_t refill_rows;
	uint32_t refill_next;

	/* Whether a row nearer than the last one returned is dropped */
	bool	 drop_late;
	Distance last_returned;
	bool	 pulled;
} PrismQueue;

void prism_queue_init(PrismQueue *queue, VsMemCtx memctx);

void prism_queue_begin(
		PrismQueue *queue, uint32_t pool, bool grow_refills, bool drop_late);

/* ----------------------------------------------------------------
 * Batch
 * ---------------------------------------------------------------- */

typedef struct PrismBatch
{
	PrismOperator base;

	/* The query has no distances, so rows are given at NaN */
	bool undefined;
} PrismBatch;

void prism_batch_init(PrismBatch *batch);

#endif /* PRISM_SCAN_OPERATORS_H */
