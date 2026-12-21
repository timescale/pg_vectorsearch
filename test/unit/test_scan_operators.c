/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_scan_operators.c - Unit tests for the scan's chain of operators
 */

#include <math.h>

#include "index/scan_operators.h"
#include "vs_test.h"

TEST_GROUP(ScanOperators);
TEST_MEMCTX_FIXTURE();

typedef struct Chain
{
	VsMemCtx	memctx;
	PrismBatch	batch;
	PrismQueue	queue;
	PrismRerank rerank;
	PrismSource source;
} Chain;

/* A chain that passes rows through, over the rows 1..n at distance id. */
static void
chain_open(Chain *c, VsTopKEntry *rows, uint32_t n, uint32_t pool)
{
	c->memctx = vs_memctx_create(NULL, "operator test");
	prism_source_init(&c->source, c->memctx, false);
	prism_rerank_init(&c->rerank, c->memctx);
	prism_queue_init(&c->queue, c->memctx);
	prism_batch_init(&c->batch);
	prism_operator_add_child(&c->rerank.base, &c->source.base);
	prism_operator_add_child(&c->queue.base, &c->rerank.base);
	prism_operator_add_child(&c->batch.base, &c->queue.base);

	for (uint32_t i = 0; i < n; i++)
		rows[i] = (VsTopKEntry){.id = i + 1, .distance = (Distance)(i + 1)};
	/* Scored out of order, as a scan finds them */
	VsTopKEntry first = rows[0];
	rows[0]			  = rows[n - 1];
	rows[n - 1]		  = first;

	prism_operator_reset(&c->batch.base);
	prism_source_put(&c->source, rows, n);
	prism_rerank_begin(&c->rerank, NULL, NULL, 0);
	prism_queue_begin(&c->queue, pool, true, true);
}

TEST(chain_gives_every_row_once_in_order_by_batches)
{
	Chain		c;
	VsTopKEntry rows[10];
	uint32_t	n;
	uint64_t	next_id = 1;

	chain_open(&c, rows, 10, 5);

	for (int batch = 0; batch < 4; batch++)
	{
		const VsTopKEntry *taken =
				prism_operator_take(&c.batch.base, 3, 0, &n);

		ASSERT_NOT_NULL(taken, "rows are left");
		ASSERT_EQ(batch < 3 ? 3 : 1, n, "a batch is k rows, or what is left");
		for (uint32_t i = 0; i < n; i++)
			ASSERT_EQ(next_id++, taken[i].id, "nearest first, across batches");
	}
	ASSERT_NULL(
			prism_operator_take(&c.batch.base, 3, 0, &n),
			"nothing is left after that");

	vs_memctx_delete(c.memctx);
}

TEST(first_pull_takes_a_pool_and_no_more)
{
	Chain		c;
	VsTopKEntry rows[20];
	uint32_t	n;

	chain_open(&c, rows, 20, 6);
	prism_operator_take(&c.batch.base, 2, 0, &n);

	ASSERT_EQ(6, c.source.rows_given, "the pool, and not every row");
	ASSERT_EQ(
			4,
			prism_candidate_store_remaining(c.queue.rows),
			"the rest of the pool waits in the queue");

	vs_memctx_delete(c.memctx);
}

TEST(batch_gives_undefined_distances_as_nan)
{
	Chain		c;
	VsTopKEntry rows[4];
	uint32_t	n;

	chain_open(&c, rows, 4, 4);
	c.batch.undefined = true;

	const VsTopKEntry *taken = prism_operator_take(&c.batch.base, 2, 0, &n);

	ASSERT_EQ(2, n, "two rows");
	ASSERT_EQ(1, taken[0].id, "in order of their distances");
	ASSERT_TRUE(isnan(taken[0].distance), "which the caller does not see");

	vs_memctx_delete(c.memctx);
}

TEST(reset_lets_the_chain_serve_another_query)
{
	Chain		c;
	VsTopKEntry rows[6];
	uint32_t	n;

	chain_open(&c, rows, 6, 6);
	prism_operator_take(&c.batch.base, 4, 0, &n);

	VsTopKEntry again[3] = {
			{.id = 7, .distance = 1.0f},
			{.id = 8, .distance = 2.0f},
			{.id = 9, .distance = 3.0f},
	};
	prism_operator_reset(&c.batch.base);
	prism_source_put(&c.source, again, 3);
	prism_queue_begin(&c.queue, 3, true, true);

	const VsTopKEntry *taken = prism_operator_take(&c.batch.base, 5, 0, &n);

	ASSERT_EQ(3, n, "the rows of the new query only");
	ASSERT_EQ(7, taken[0].id, "from its nearest");
	ASSERT_EQ(3, c.source.rows_given, "counted afresh");

	vs_memctx_delete(c.memctx);
}
