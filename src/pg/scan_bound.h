/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * scan_bound.h - row target for a prism scan
 *
 * A scan asks, at rescan, how many rows the query above it will pull, so
 * its top-k is sized for the query instead of a fixed default. Registers
 * an ExecutorRun_hook that only records which query is running; the
 * resolution itself happens inside the scan (see scan_bound.c).
 */

#ifndef SCAN_BOUND_H
#define SCAN_BOUND_H

#include <access/genam.h>

/* Install the ExecutorRun hook. Called once, from _PG_init. */
void prism_scan_bound_init(void);

/*
 * Rows this scan should size its top-k for, already seeded for any filter
 * the executor applies above it. 0 when the scan does not run under a
 * usable LIMIT, in which case the caller keeps its default sizing.
 *
 * Sets *keep_ties when the node that consumes the rows can order a run
 * of rows the index ranks equally -- an Incremental Sort breaking the
 * tie on another column, or a WITH TIES limit. Both need the whole run
 * rather than the first k of it. Always assigned.
 *
 * A scan that gets it buffers the whole run, which work_mem does not
 * bound; see the keep_ties field in algo/topk.h. Queries without such a
 * node are unaffected, which is what keeps that cost off the common
 * path.
 */
uint32_t prism_scan_bound(IndexScanDesc scan, bool *keep_ties);

/*
 * Inflate a row target for a filter applied above the scan, from the
 * estimated surviving fraction. Shared by the executor's sizing and the
 * cost model so both price the same pool.
 */
uint32_t prism_scan_inflate_for_filter(uint32_t k, double selectivity);

#endif /* SCAN_BOUND_H */
