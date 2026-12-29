/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * storage.h - Unified I/O abstraction for index page access
 *
 * VsStorageOps is a vtable for page and vector I/O. VsStorage is a
 * base struct containing an ops pointer that implementations embed as
 * their first member, adding implementation-specific context fields.
 *
 * WAL logging and durability are internal to each implementation —
 * callers just see read/release/write/commit.
 *
 * Standalone: embed in a struct with an array of malloc'd 8KB buffers
 * PG mode:    embed in VsPgStorage with Relation + buffer cache
 * Cloud:      embed with remote block store handle (future)
 *
 * Caller pattern:
 *
 *   // Search (read-only hot path)
 *   Page page = vs_storage_read_page(s, blkno);
 *   // ... scan page entries ...
 *   vs_storage_release_page(s, blkno);
 *
 *   // Build (write path)
 *   Page page = vs_storage_new_page(s, &blkno);
 *   prism_centroid_page_init(page, level);
 *   prism_centroid_page_add(page, dim, ...);
 *   vs_storage_commit_page(s, blkno);
 */

#ifndef VS_STORAGE_H
#define VS_STORAGE_H

#include "algo/topk.h"
#include "core/types.h"

#ifdef VS_STANDALONE
#include "standalone/pg_compat.h"
#else
#include <postgres.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <storage/bufpage.h>
#pragma GCC diagnostic pop
#include <storage/itemptr.h>
#endif

typedef struct VsStorage VsStorage;

typedef struct VsStorageOps
{
	/* Read path */
	Page (*read_page)(VsStorage *self, BlockNumber blkno);
	void (*release_page)(VsStorage *self, BlockNumber blkno);

	/*
	 * Advisory async prefetch: hint that blkno will be read soon so the
	 * implementation can start the I/O (e.g. posix_fadvise via
	 * PrefetchBuffer). Best-effort -- a later read_page still performs the
	 * actual read. NULL = unsupported; callers reach it through
	 * vs_storage_prefetch(), which tolerates a NULL op and an invalid block.
	 */
	void (*prefetch)(VsStorage *self, BlockNumber blkno);

	/*
	 * As prefetch, for nblocks consecutive pages starting at blkno, as one
	 * request. Blocks past the end of the storage are ignored. NULL =
	 * unsupported; callers reach it through vs_storage_prefetch_range().
	 */
	void (*prefetch_range)(
			VsStorage *self, BlockNumber blkno, uint32_t nblocks);

	/* Write path (durability/WAL is internal to implementation) */
	Page (*write_page)(VsStorage *self, BlockNumber blkno);
	Page (*new_page)(VsStorage *self, BlockNumber *blkno_out);
	void (*commit_page)(VsStorage *self, BlockNumber blkno);

	/*
	 * Bulk extend: pre-allocate npages contiguous pages.
	 * Returns the first block number. NULL = not supported.
	 */
	BlockNumber (*extend)(VsStorage *self, uint32_t npages);

	/*
	 * Replace the estimated distances of tuples with exact ones.
	 *
	 * The implementation fetches the full vectors, in the order that suits
	 * it, and computes their distance to the query. A tuple with an error
	 * of zero is exact already and is not fetched. A tuple whose row is
	 * not visible to the scan is dropped.
	 *
	 * Changes the tuples that the array points to, and may reorder the
	 * array. Returns how many tuples are left at the front of it. NULL means
	 * that the storage has no full vectors to rerank with.
	 */
	uint32_t (*rerank)(
			VsStorage	*self,
			const float *query,
			Dimension	 dim,
			PrismTuple **tuples,
			uint32_t	 ntuples);
} VsStorageOps;

struct VsStorage
{
	const VsStorageOps *ops;
};

/* ----------------------------------------------------------------
 * Inline wrappers — hide s->ops->fn(s, ...) behind clean calls
 * ---------------------------------------------------------------- */

static inline Page
vs_storage_read_page(VsStorage *s, BlockNumber blkno)
{
	/* Every caller
	 * holds an initialized storage; the analyzer cannot see that across
	 * the ops table. */
	/* NOLINTNEXTLINE(clang-analyzer-core.NullDereference) */
	return s->ops->read_page(s, blkno);
}

static inline void
vs_storage_release_page(VsStorage *s, BlockNumber blkno)
{
	s->ops->release_page(s, blkno);
}

static inline void
vs_storage_prefetch(VsStorage *s, BlockNumber blkno)
{
	if (s != NULL && s->ops->prefetch != NULL && blkno != InvalidBlockNumber)
		s->ops->prefetch(s, blkno);
}

static inline void
vs_storage_prefetch_range(VsStorage *s, BlockNumber blkno, uint32_t nblocks)
{
	if (s != NULL && s->ops->prefetch_range != NULL &&
		blkno != InvalidBlockNumber && nblocks > 0)
		s->ops->prefetch_range(s, blkno, nblocks);
}

static inline Page
vs_storage_write_page(VsStorage *s, BlockNumber blkno)
{
	return s->ops->write_page(s, blkno);
}

static inline Page
vs_storage_new_page(VsStorage *s, BlockNumber *blkno_out)
{
	return s->ops->new_page(s, blkno_out);
}

static inline void
vs_storage_commit_page(VsStorage *s, BlockNumber blkno)
{
	s->ops->commit_page(s, blkno);
}

static inline BlockNumber
vs_storage_extend(VsStorage *s, uint32_t npages)
{
	if (s->ops->extend != NULL)
		return s->ops->extend(s, npages);
	return InvalidBlockNumber;
}

static inline uint32_t
vs_storage_rerank(
		VsStorage	*s,
		const float *query,
		Dimension	 dim,
		PrismTuple **tuples,
		uint32_t	 ntuples)
{
	return s->ops->rerank(s, query, dim, tuples, ntuples);
}

#endif /* VS_STORAGE_H */
