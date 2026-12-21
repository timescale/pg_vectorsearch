/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * query.h - Zero-allocation query execution
 *
 * Pre-allocated query context for executing queries against an
 * PrismIndex. All buffers are allocated once at creation time;
 * the query hot path does zero allocations.
 */

#ifndef PRISM_STANDALONE_QUERY_H
#define PRISM_STANDALONE_QUERY_H

#include "algo/topk.h"
#include "index/centroid_search.h"
#include "index/posting_scan.h"
#include "standalone/index.h"

/* Opaque query context */
typedef struct PrismQueryCtx PrismQueryCtx;

/*
 * Create a query context for the given index.
 *
 * Pre-allocates all buffers needed for beam search, cluster scan,
 * and top-K collection. max_k and max_nprobe define the upper
 * bounds for query parameters.
 *
 * Returns NULL on failure.
 */
PrismQueryCtx *
prism_query_ctx_create(PrismIndex *idx, uint32_t max_k, uint32_t max_nprobe);

/*
 * Free query context and all owned buffers.
 */
void prism_query_ctx_destroy(PrismQueryCtx *ctx);

/*
 * Execute a query. Zero allocations on this path.
 *
 * Finds the k nearest neighbors by:
 *   1. Beam search over centroid pages → nprobe clusters
 *   2. Scan posting lists in selected clusters
 *   3. Return top-k result IDs
 *
 * result_ids must have space for k entries.
 * Returns actual number of results (<= k).
 */
uint32_t prism_query_exec(
		PrismQueryCtx *ctx,
		const float	  *query,
		uint32_t	   k,
		uint32_t	   nprobe,
		VsDistanceMode mode,
		bool		   rerank,
		uint32_t	  *result_ids);

/*
 * Begin sizes the first batch to min(k, max_k). Next returns rows nearest
 * first and can continue beyond that batch. End stops the query.
 *
 * Begin returns false if the index has no paged posting lists, which is
 * the only format a query can be pulled from row by row.
 * prism_query_ctx_pullable says so without running a query.
 */
bool prism_query_ctx_pullable(const PrismQueryCtx *ctx);
bool prism_query_ctx_begin(
		PrismQueryCtx *ctx,
		const float	  *query,
		uint32_t	   k,
		uint32_t	   nprobe,
		VsDistanceMode mode,
		bool		   rerank);
bool prism_query_ctx_next(PrismQueryCtx *ctx, uint32_t *result_id);
void prism_query_ctx_end(PrismQueryCtx *ctx);

/* Time the last query spent routing to posting lists, in nanoseconds. */
uint64_t prism_query_ctx_last_routing_ns(const PrismQueryCtx *ctx);

/* Memory the query context holds, in bytes: its buffers and whatever its
 * queries have left allocated. */
size_t prism_query_ctx_memory(const PrismQueryCtx *ctx);

/*
 * Score a cluster begun with prism_posting_scan_begin_flat or
 * prism_posting_scan_begin_cluster. A flat buffer has no page header, so it
 * goes straight to the AoS kernel; a paged chain goes to
 * prism_posting_scan_cluster.
 */
void
prism_posting_scan_cluster_standalone(PrismPostingScan *scan, VsTopK *topk);

#endif /* PRISM_STANDALONE_QUERY_H */
