/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * exec_state.h - What the stages of a scan have in common
 */

#ifndef PRISM_EXEC_STATE_H
#define PRISM_EXEC_STATE_H

#include <stdint.h>
#include <time.h>

#include "core/memory.h"
#include "core/platform.h"
#include "core/types.h"
#include "index/storage.h"

/* Statistics of one query. */
typedef struct PrismQueryStats
{
	uint32_t centroid_pages_read;
	uint32_t posting_pages_read;
	uint32_t posting_pages_skipped; /* tombstoned all-dead pages skipped */
	uint32_t posting_entries_scanned;
	uint32_t clusters_scanned;
	uint32_t shortlisted; /* tuples that shortlisting returned */
	/* Adaptive probing was on, and it ended the scan before nprobe lists. */
	bool adaptive_probing;
	bool stopped_early;
	/* Per-phase wall time in nanoseconds (0 when not measured). */
	uint64_t centroid_ns; /* query rotation + centroid beam search */
	uint64_t posting_ns;  /* cluster scan + candidate extraction */
	uint64_t rerank_ns;	  /* exact-distance rerank (heap fetches) */
	uint64_t rotation_ns; /* query rotation P^T*query (part of centroid_ns) */
	/* Routing-quality diagnostic: deepest probe rank (0-based) among the
	 * final top-k results, i.e. how many probed clusters were needed. */
	uint32_t max_contrib_rank;
} PrismQueryStats;

/*
 * The state that all stages of a scan share. Every stage gets it when it is
 * initialized, and it outlives the stages. The members in the second group
 * change with each query, so a stage reads them when it needs them and
 * keeps no copies.
 */
typedef struct PrismExecState
{
	/* Owns the memory that stages keep from one query to the next */
	VsMemCtx  memctx;
	Dimension dim;

	/* The query vector, which is normalized under cosine distance */
	const float *query;
	/* Where the full vectors are read */
	VsStorage *storage;
	/* Where stages record what they did, or NULL */
	PrismQueryStats *stats;
} PrismExecState;

/* Monotonic nanosecond clock for the timings in PrismQueryStats. */
static inline uint64_t
prism_now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * VS_NS_PER_SEC + (uint64_t)ts.tv_nsec;
}

#endif /* PRISM_EXEC_STATE_H */
