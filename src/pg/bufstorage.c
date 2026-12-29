/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * bufstorage.c - PG buffer cache VsStorage implementation
 *
 * Read path:  ReadBuffer + LockBuffer(SHARE) -> return page
 *             UnlockReleaseBuffer on release
 *
 * Write path: ReadBufferExtended(P_NEW) + exclusive lock
 *             GenericXLogStart/RegisterBuffer/Finish for WAL
 *             Commit releases buffer
 */

#include <postgres.h>

#include <access/generic_xlog.h>
#include <access/heapam.h>
#include <access/htup_details.h>
#include <access/tableam.h>
#include <catalog/pg_am_d.h>
#include <executor/tuptable.h>
#include <pgstat.h>
#include <storage/buf_internals.h>
#include <storage/bufmgr.h>
#include <storage/fd.h>
#include <storage/read_stream.h>
#include <utils/memutils.h>
#include <utils/snapmgr.h>

#include "algo/distance.h"
#include "algo/topk.h"
#include "algo/vecops.h"
#include "amcache.h"
#include "index/posting_page.h"
#include "pg/bufstorage.h"
#include "support_pg.h"
#include "typeinfo.h"

/* Downcast from base to concrete type */
#define PG_STORAGE(self) ((VsPgStorage *)(self))

/* ----------------------------------------------------------------
 * Backend-local buffer-id cache (prism.recent_buffers)
 *
 * ~22% of warm query CPU is BufTableLookup hash probes inside
 * ReadBuffer, for index pages that essentially never leave
 * shared_buffers. Remember the buffer id per block (per backend) and
 * re-pin it via ReadRecentBuffer, which validates the tag and pins
 * without touching the buffer mapping table. A stale id (page evicted
 * or buffer reused) just fails validation and falls back to
 * ReadBuffer, which refreshes the cached id — correctness never
 * depends on the cache.
 *
 * The cache stores 4-byte buffer ids, not page data, so it does not
 * duplicate shared_buffers (~11 MB per backend for a 21 GB index).
 * One relation is cached at a time per backend; switching indexes
 * swaps the cache.
 * ---------------------------------------------------------------- */
static bool			  g_recent_buffers = true;
static RelFileLocator g_bufcache_locator; /* zeroed = invalid */
static Buffer		 *g_bufcache	 = NULL;
static BlockNumber	  g_bufcache_len = 0;
static MemoryContext  g_bufcache_ctx = NULL;

void
vs_pg_storage_set_recent_buffers(bool enabled)
{
	g_recent_buffers = enabled;
}

static inline Buffer *
bufcache_slot(Relation index, BlockNumber blkno)
{
	const RelFileLocator *loc = &index->rd_locator;

	if (unlikely(
				g_bufcache == NULL ||
				!RelFileLocatorEquals(g_bufcache_locator, *loc)))
	{
		BlockNumber nblocks = RelationGetNumberOfBlocks(index);

		/* Headroom so post-build inserts don't invalidate the cache. */
		nblocks += nblocks / 8 + 1024;

		/* Backend-lifetime cache data belongs under CacheMemoryContext
		 * (as a named child, so it is attributed in
		 * pg_backend_memory_contexts rather than hiding in the top
		 * context). */
		if (g_bufcache_ctx == NULL)
			g_bufcache_ctx = AllocSetContextCreate(
					CacheMemoryContext,
					"prism recent-buffers cache",
					ALLOCSET_START_SMALL_SIZES);

		if (g_bufcache != NULL)
			pfree(g_bufcache);
		g_bufcache = MemoryContextAlloc(
				g_bufcache_ctx, (Size)nblocks * sizeof(Buffer));
		for (BlockNumber i = 0; i < nblocks; i++)
			g_bufcache[i] = InvalidBuffer;
		g_bufcache_len	   = nblocks;
		g_bufcache_locator = *loc;

		/*
		 * Eagerly seed the cache from the buffer descriptors instead of
		 * populating one miss at a time: measured 38% of reads in a
		 * fresh backend (14% even warmed) fall through to the shared
		 * buffer-mapping hash purely because a slot was never
		 * populated. The tags are read WITHOUT the header lock -- a
		 * torn or stale id is harmless because ReadRecentBuffer
		 * re-validates the tag under its own pin, exactly as it does
		 * for ids that went stale after a normal miss fill.
		 */
		for (int b = 0; b < NBuffers; b++)
		{
			BufferDesc *hdr = GetBufferDescriptor(b);

			if (BufTagMatchesRelFileLocator(&hdr->tag, loc) &&
				BufTagGetForkNum(&hdr->tag) == MAIN_FORKNUM &&
				hdr->tag.blockNum < g_bufcache_len)
				g_bufcache[hdr->tag.blockNum] = BufferDescriptorGetBuffer(hdr);
		}
	}

	if (unlikely(blkno >= g_bufcache_len))
		return NULL;
	return &g_bufcache[blkno];
}

/* ----------------------------------------------------------------
 * Read path
 * ---------------------------------------------------------------- */

/* Buffer-id cache effectiveness counters (diagnostic; exposed via
 * vs_routing_stats). */
uint64_t vs_bufcache_hits;
uint64_t vs_bufcache_cold;
uint64_t vs_bufcache_stale;

static Page
pg_read_page(VsStorage *self, BlockNumber blkno)
{
	VsPgStorage *s = PG_STORAGE(self);
	Buffer		 buf;

	/* One pinned buffer at a time: a read before the previous release
	 * would overwrite cur_buf and leak its pin. */
	Assert(s->cur_buf == InvalidBuffer);

	if (g_recent_buffers)
	{
		Buffer *slot = bufcache_slot(s->index, blkno);

		if (slot != NULL && *slot != InvalidBuffer &&
			ReadRecentBuffer(s->index->rd_locator, MAIN_FORKNUM, blkno, *slot))
		{
			buf = *slot;
			vs_bufcache_hits++;
			/*
			 * ReadRecentBuffer counts the hit in the backend-wide
			 * pgBufferUsage (EXPLAIN BUFFERS) but, taking a locator rather
			 * than a Relation, cannot attribute it to the index the way
			 * ReadBuffer does. Do that here, or pg_statio_*_indexes shows a
			 * warm prism index with almost no block hits. A hit is also a
			 * fetch, and the view reports the difference as blocks read.
			 */
			pgstat_count_buffer_read(s->index);
			pgstat_count_buffer_hit(s->index);
		}
		else
		{
			/* Diagnostic: distinguish never-populated slots (first
			 * touch) from stale ids (eviction churn). */
			if (slot == NULL || *slot == InvalidBuffer)
				vs_bufcache_cold++;
			else
				vs_bufcache_stale++;
			buf = ReadBuffer(s->index, blkno);
			if (slot != NULL)
				*slot = buf;
		}
	}
	else
		buf = ReadBuffer(s->index, blkno);

	LockBuffer(buf, BUFFER_LOCK_SHARE);
	s->cur_buf = buf;
	s->read_count++;

	return BufferGetPage(buf);
}

static void
pg_release_page(VsStorage *self, BlockNumber blkno)
{
	VsPgStorage *s = PG_STORAGE(self);

	(void)blkno;
	/* A page opened for writing must be committed, not released. */
	Assert(s->xlog == NULL);
	UnlockReleaseBuffer(s->cur_buf);
	s->cur_buf = InvalidBuffer;
}

/*
 * Issue an async prefetch (posix_fadvise WILLNEED) for one index page so a
 * batch of upcoming random reads can overlap instead of stalling serially on
 * a cold cache. No-op for pages already in shared buffers. Gated on
 * effective_io_concurrency so an operator can disable prefetching (0).
 */
static void
pg_prefetch_page(VsStorage *self, BlockNumber blkno)
{
	VsPgStorage *s = PG_STORAGE(self);

	if (effective_io_concurrency == 0)
		return;

	PrefetchBuffer(s->index, MAIN_FORKNUM, blkno);
}

/*
 * Whether the recent-buffers cache places blkno in shared buffers right now.
 * Reads the buffer's tag without its lock, so the answer can be out of date
 * either way. Good enough to decide whether an advisory prefetch is worth
 * issuing.
 */
static inline bool
bufcache_in_memory(const VsPgStorage *s, BlockNumber blkno)
{
	if (g_bufcache == NULL || blkno >= g_bufcache_len ||
		!RelFileLocatorEquals(g_bufcache_locator, s->index->rd_locator))
		return false;

	Buffer buf = g_bufcache[blkno];

	if (buf <= 0 || buf > NBuffers)
		return false;

	const BufferDesc *desc = GetBufferDescriptor(buf - 1);

	return BufTagMatchesRelFileLocator(&desc->tag, &s->index->rd_locator) &&
		   BufTagGetForkNum(&desc->tag) == MAIN_FORKNUM &&
		   desc->tag.blockNum == blkno;
}

/*
 * Prefetch a run of consecutive index pages with one request, so that the
 * kernel reads a posting list's continuation pages in one piece while the
 * scan is still busy with earlier lists. A run whose first page is in
 * shared buffers was read not long ago, and the rest of it with it.
 *
 * smgrprefetch() must not be called with direct I/O, where there is no
 * kernel page cache to read into.
 */
static void
pg_prefetch_range(VsStorage *self, BlockNumber blkno, uint32_t nblocks)
{
	VsPgStorage *s = PG_STORAGE(self);

	if (effective_io_concurrency == 0 ||
		(io_direct_flags & IO_DIRECT_DATA) != 0 ||
		bufcache_in_memory(s, blkno))
		return;

	if (s->prefetch_nblocks == 0)
		s->prefetch_nblocks = RelationGetNumberOfBlocks(s->index);
	if (blkno >= s->prefetch_nblocks)
		return;
	if (nblocks > s->prefetch_nblocks - blkno)
		nblocks = s->prefetch_nblocks - blkno;

	/* A run that crosses a segment boundary is advised up to the boundary. */
	BlockNumber seg_left = RELSEG_SIZE - blkno % RELSEG_SIZE;

	if (nblocks > seg_left)
		nblocks = seg_left;

	smgrprefetch(RelationGetSmgr(s->index), MAIN_FORKNUM, blkno, (int)nblocks);
}

/* ----------------------------------------------------------------
 * Write path
 * ---------------------------------------------------------------- */

/*
 * Writes outside a build go through one generic WAL record per page.
 * write_page and new_page lock the buffer, start the record and register the
 * page, then hand the caller the registered copy (the "image") to edit, never
 * the shared buffer. commit_page finishes the record: GenericXLogFinish
 * compares the image with the untouched buffer and, inside one critical
 * section, copies the image into the buffer and logs the bytes that changed.
 * So an ERROR in the caller can never leave a partial edit in the buffer: the
 * image is discarded with the transaction's memory, the buffer is as it was
 * logged, and the next write diffs against what a standby also holds.
 *
 * A new page is registered with GENERIC_XLOG_FULL_IMAGE: its old content is
 * uninitialised, so there is nothing meaningful to diff against. PostgreSQL's
 * usual full_page_writes rules still apply on top of that.
 *
 * The record must outlive any working context the caller switches to or
 * resets while the page is open, so it is allocated in the (sub)transaction's
 * context; an ERROR frees it with that (sub)transaction. During a build, pages
 * are edited in place and covered by log_newpage_range() at the end instead.
 */
static Page
pg_begin_write(VsPgStorage *s, Buffer buf, int flags)
{
	s->cur_buf = buf;
	if (s->build_mode)
		return BufferGetPage(buf);

	MemoryContext old = MemoryContextSwitchTo(CurTransactionContext);

	s->xlog = GenericXLogStart(s->index);
	MemoryContextSwitchTo(old);
	s->xlog_page = GenericXLogRegisterBuffer(s->xlog, buf, flags);
	return s->xlog_page;
}

static Page
pg_write_page(VsStorage *self, BlockNumber blkno)
{
	VsPgStorage *s = PG_STORAGE(self);

	Assert(s->cur_buf == InvalidBuffer);

	Buffer buf = ReadBuffer(s->index, blkno);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	return pg_begin_write(s, buf, 0);
}

static Page
pg_new_page(VsStorage *self, BlockNumber *blkno_out)
{
	VsPgStorage *s = PG_STORAGE(self);

	Assert(s->cur_buf == InvalidBuffer);

	Buffer buf = ReadBufferExtended(
			s->index, MAIN_FORKNUM, P_NEW, RBM_NORMAL, NULL);
	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);

	*blkno_out = BufferGetBlockNumber(buf);
	return pg_begin_write(s, buf, GENERIC_XLOG_FULL_IMAGE);
}

static void
pg_commit_page(VsStorage *self, BlockNumber blkno)
{
	VsPgStorage *s = PG_STORAGE(self);

	(void)blkno;
	Assert(s->cur_buf != InvalidBuffer);
	Assert(s->build_mode || s->xlog != NULL);

	if (s->build_mode)
	{
		/* During index build, skip per-page WAL logging.
		 * log_newpage_range() at the end covers all pages. */
		MarkBufferDirty(s->cur_buf);
	}
	else
	{
		/*
		 * prism pages store their data in the content area between pd_lower
		 * and pd_upper -- the region PostgreSQL treats as the free "hole":
		 * generic WAL omits it from the logged image and zeroes it on finish
		 * and redo. Cover the hole (pd_lower = pd_upper) on the edited image
		 * so the entire page is preserved; prism never reads pd_lower back
		 * (scans locate data via PageGetContents / pd_special, and centroid
		 * pages derive their metadata cursor from entry_count -- see
		 * prism_centroid_meta_end, which exists because of this overwrite).
		 *
		 * The buffer may still have a hole (a page last written by a build).
		 * Generic WAL then logs the newly covered range in full, so the first
		 * write to such a page logs most of it; later writes log only the
		 * change.
		 */
		PageHeader ph = (PageHeader)s->xlog_page;

		ph->pd_lower = ph->pd_upper;
		GenericXLogFinish(s->xlog);
		s->xlog		 = NULL;
		s->xlog_page = NULL;
	}

	UnlockReleaseBuffer(s->cur_buf);
	s->cur_buf = InvalidBuffer;
}

/* ----------------------------------------------------------------
 * Bulk extend: pre-allocate contiguous pages
 * ---------------------------------------------------------------- */

static BlockNumber
pg_extend(VsStorage *self, uint32_t npages)
{
	VsPgStorage *s = PG_STORAGE(self);

	BlockNumber start	  = InvalidBlockNumber;
	uint32_t	remaining = npages;

	while (remaining > 0)
	{
		uint32_t batch	 = Min(remaining, 512);
		Buffer	*buffers = palloc(batch * sizeof(Buffer));
		uint32_t got	 = 0;

		BlockNumber batch_start = ExtendBufferedRelBy(
				BMR_REL(s->index),
				MAIN_FORKNUM,
				NULL,
				0,
				batch,
				buffers,
				&got);

		if (start == InvalidBlockNumber)
			start = batch_start;

		for (uint32_t i = 0; i < got; i++)
			ReleaseBuffer(buffers[i]);

		pfree(buffers);
		remaining -= got;
	}

	return start;
}

/* ----------------------------------------------------------------
 * Rerank: fetch vectors from heap, compute exact L2
 * ---------------------------------------------------------------- */

/* Comparator for sorting candidate indices by TID block order */
static int
cmp_tid_order(const void *a, const void *b, void *arg)
{
	const PrismTuple *cands = arg;

	/* Encoded ids are (block << 16) | offset — strictly monotonic in
	 * (block, offset), so raw id comparison IS TID order; no need to
	 * decode both TIDs on every comparison. */
	uint64_t id_a = cands[*(const uint32_t *)a].id;
	uint64_t id_b = cands[*(const uint32_t *)b].id;

	if (id_a < id_b)
		return -1;
	if (id_a > id_b)
		return 1;
	return 0;
}

/*
 * pg_rerank - Rerank candidates with exact L2 distances.
 *
 * Fetches full-precision vectors from the heap table and computes
 * exact L2 distance for candidates with nonzero error. Candidates
 * are visited in TID block-number order to minimize buffer cache
 * thrash — sequential block access avoids re-pinning the same
 * buffer multiple times.
 *
 * Rows are fetched under the scan's snapshot, following HOT chains the way
 * the executor's own heap fetch does. A candidate whose row is not visible is
 * left out: the executor would discard it anyway, so keeping it would only
 * take a top-k slot from a visible row. Its vector is never read either,
 * which matters because an aborted insert or a vacuumed delete may already
 * have made its TOAST chunks unreadable.
 */
static uint32_t
pg_rerank(
		VsStorage		 *self,
		const float		 *query,
		Dimension		  dim,
		const PrismTuple *candidates,
		uint32_t		  count,
		uint32_t		  keep,
		bool			  keep_ties,
		uint32_t		 *out_indices,
		Distance		 *out_distances)
{
	VsPgStorage *s = PG_STORAGE(self);

	if (s->rel == NULL || count == 0)
		return 0;

	AttrNumber vec_attnum = s->index->rd_index->indkey.values[0];

	/*
	 * Widening buffer for a vec16 heap column, allocated once per rerank
	 * call -- rerank runs once per query over the whole candidate set, so this
	 * is not a per-tuple allocation.
	 */
	Vec32Access input = vec32_access(s->type_info, dim, CurrentMemoryContext);

	/* Sort by TID block order for sequential I/O */
	uint32_t *order = palloc(count * sizeof(uint32_t));
	for (uint32_t i = 0; i < count; i++)
		order[i] = i;
	qsort_arg(
			order, count, sizeof(uint32_t), cmp_tid_order, (void *)candidates);

	VsTopK topk;
	vs_topk_init(&topk, keep);
	topk.keep_ties = keep_ties;

	Assert(s->snapshot != NULL);
	TupleTableSlot *slot = table_slot_create(s->rel, NULL);
#if PG_VERSION_NUM >= 190000
	IndexFetchTableData *fetch = table_index_fetch_begin(s->rel, SO_NONE);
#else
	IndexFetchTableData *fetch = table_index_fetch_begin(s->rel);
#endif

	for (uint32_t i = 0; i < count; i++)
	{
		uint32_t idx = order[i];

		Distance d;
		if (candidates[idx].error == 0.0f)
		{
			d = candidates[idx].distance;
		}
		else
		{
			ItemPointerData tid = prism_posting_decode_tid(candidates[idx].id);
			bool			call_again = false;
			bool			all_dead   = false;
			if (!table_index_fetch_tuple(
						fetch,
						&tid,
						s->snapshot,
						slot,
						&call_again,
						&all_dead))
				continue;

			bool  isnull;
			Datum val = slot_getattr(slot, vec_attnum, &isnull);
			if (!isnull)
			{
				Vec32Ref qref = {.data = query, .dim = dim};
				Vec32Ref vref = vec32_read(&input, val);
				d			  = vs_distance(qref, vref, s->metric);
			}
			else
			{
				d = candidates[idx].distance;
			}
			ExecClearTuple(slot);
		}

		vs_topk_insert_unique(&topk, d, 0.0f, (uint64_t)idx);
	}

	table_index_fetch_end(fetch);
	ExecDropSingleTupleTableSlot(slot);

	PrismTuple *entries = palloc(topk.cand_count * sizeof(PrismTuple));
	uint32_t	nresults;
	vs_topk_extract_sorted_unique(&topk, entries, &nresults);

	if (keep_ties)
		nresults = vs_topk_ties_at(entries, nresults, keep);

	for (uint32_t i = 0; i < nresults; i++)
	{
		out_indices[i]	 = (uint32_t)entries[i].id;
		out_distances[i] = entries[i].distance;
	}

	pfree(entries);
	vs_topk_cleanup(&topk);
	pfree(order);

	return nresults;
}

/* ----------------------------------------------------------------
 * Heap AM rerank with read_stream
 *
 * Uses PostgreSQL's read_stream API for batched async I/O when
 * fetching heap tuples for reranking. The stream callback yields
 * block numbers in candidate order, and each buffer is processed
 * directly as it arrives.
 * ---------------------------------------------------------------- */

typedef struct RerankStreamState
{
	const PrismTuple *candidates;
	const uint32_t	 *order;
	VsTopK			 *topk;
	VsPgStorage		 *storage;
	uint32_t		  count;
	uint32_t		  pos;
} RerankStreamState;

static BlockNumber
rerank_stream_cb(
		ReadStream *stream, void *callback_private_data, void *per_buffer_data)
{
	RerankStreamState *st = callback_private_data;

	while (st->pos < st->count)
	{
		uint32_t idx = st->order[st->pos++];

		/* Already exact — insert directly, no heap fetch */
		if (st->candidates[idx].error == 0.0f)
		{
			vs_topk_insert_unique(
					st->topk,
					st->candidates[idx].distance,
					0.0f,
					(uint64_t)idx);
			continue;
		}

		*(uint32_t *)per_buffer_data = idx;
		ItemPointerData tid = prism_posting_decode_tid(st->candidates[idx].id);
		return ItemPointerGetBlockNumber(&tid);
	}

	return InvalidBlockNumber;
}

static uint32_t
pg_rerank_readstream(
		VsStorage		 *self,
		const float		 *query,
		Dimension		  dim,
		const PrismTuple *candidates,
		uint32_t		  count,
		uint32_t		  keep,
		bool			  keep_ties,
		uint32_t		 *out_indices,
		Distance		 *out_distances)
{
	VsPgStorage *s = PG_STORAGE(self);

	if (s->rel == NULL || count == 0)
		return 0;

	AttrNumber vec_attnum = s->index->rd_index->indkey.values[0];

	/* See pg_rerank: one widening buffer per call, not per candidate. */
	Vec32Access input = vec32_access(s->type_info, dim, CurrentMemoryContext);

	uint32_t *order = palloc(count * sizeof(uint32_t));
	for (uint32_t i = 0; i < count; i++)
		order[i] = i;
	qsort_arg(
			order, count, sizeof(uint32_t), cmp_tid_order, (void *)candidates);

	VsTopK topk;
	vs_topk_init(&topk, keep);
	topk.keep_ties = keep_ties;

	RerankStreamState state = {
			.candidates = candidates,
			.order		= order,
			.topk		= &topk,
			.storage	= s,
			.count		= count,
			.pos		= 0,
	};

	TupleTableSlot *slot = MakeSingleTupleTableSlot(
			RelationGetDescr(s->rel), &TTSOpsBufferHeapTuple);

	ReadStream *stream = read_stream_begin_relation(
			READ_STREAM_DEFAULT,
			NULL,
			s->rel,
			MAIN_FORKNUM,
			rerank_stream_cb,
			&state,
			sizeof(uint32_t));

	void  *per_buffer_data;
	Buffer buf;

	while (BufferIsValid(
			buf = read_stream_next_buffer(stream, &per_buffer_data)))
	{
		uint32_t		idx = *(uint32_t *)per_buffer_data;
		ItemPointerData tid = prism_posting_decode_tid(candidates[idx].id);

		/* The executor's heap fetch, on the buffer the stream pinned: follow
		 * the HOT chain under the scan's snapshot, holding the page lock for
		 * the walk only. An invisible row is left out (see pg_rerank). */
		HeapTupleData tuple;
		bool		  all_dead;
		LockBuffer(buf, BUFFER_LOCK_SHARE);
		bool found = heap_hot_search_buffer(
				&tid, s->rel, buf, s->snapshot, &tuple, &all_dead, true);
		LockBuffer(buf, BUFFER_LOCK_UNLOCK);

		if (!found)
		{
			ReleaseBuffer(buf);
			continue;
		}

		Distance d = candidates[idx].distance;
		ExecStoreBufferHeapTuple(&tuple, slot, buf);

		bool  isnull;
		Datum val = slot_getattr(slot, vec_attnum, &isnull);
		if (!isnull)
		{
			Vec32Ref qref = {.data = query, .dim = dim};
			Vec32Ref vref = vec32_read(&input, val);
			d			  = vs_distance(qref, vref, s->metric);
		}
		ExecClearTuple(slot);

		vs_topk_insert_unique(&topk, d, 0.0f, (uint64_t)idx);
		ReleaseBuffer(buf);
	}

	read_stream_end(stream);
	ExecDropSingleTupleTableSlot(slot);

	PrismTuple *entries = palloc(topk.cand_count * sizeof(PrismTuple));
	uint32_t	nresults;
	vs_topk_extract_sorted_unique(&topk, entries, &nresults);

	if (keep_ties)
		nresults = vs_topk_ties_at(entries, nresults, keep);

	for (uint32_t i = 0; i < nresults; i++)
	{
		out_indices[i]	 = (uint32_t)entries[i].id;
		out_distances[i] = entries[i].distance;
	}

	pfree(entries);
	vs_topk_cleanup(&topk);
	pfree(order);

	return nresults;
}

/* ----------------------------------------------------------------
 * Static vtables
 * ---------------------------------------------------------------- */

static const VsStorageOps pg_storage_ops = {
		.read_page		= pg_read_page,
		.release_page	= pg_release_page,
		.prefetch		= pg_prefetch_page,
		.prefetch_range = pg_prefetch_range,
		.write_page		= pg_write_page,
		.new_page		= pg_new_page,
		.commit_page	= pg_commit_page,
		.extend			= pg_extend,
		.rerank			= pg_rerank,
};

/*
 * Read for a caller that sweeps the index rather than following a query's
 * access pattern -- inspection. Identical to pg_read_page minus the
 * recent-buffer cache, which for a sweep is worse than useless: its slots
 * would fill with blocks no query asks for again, evicting the ones the
 * query path reuses, and its hit/cold/stale counters would report the sweep
 * instead of the workload they exist to measure.
 *
 * A separate entry in the ops table rather than a flag inside pg_read_page:
 * the query path reads a page for every posting page it scans, and should
 * not test a condition that only inspection can change.
 */
static Page
pg_read_page_nocache(VsStorage *self, BlockNumber blkno)
{
	VsPgStorage *s	 = PG_STORAGE(self);
	Buffer		 buf = ReadBuffer(s->index, blkno);

	LockBuffer(buf, BUFFER_LOCK_SHARE);
	s->cur_buf = buf;
	s->read_count++;

	return BufferGetPage(buf);
}

static const VsStorageOps pg_storage_readstream_ops = {
		.read_page		= pg_read_page,
		.release_page	= pg_release_page,
		.prefetch		= pg_prefetch_page,
		.prefetch_range = pg_prefetch_range,
		.write_page		= pg_write_page,
		.new_page		= pg_new_page,
		.commit_page	= pg_commit_page,
		.extend			= pg_extend,
		.rerank			= pg_rerank_readstream,
};

/* Inspection: the standard ops with the cache-bypassing read. */
static const VsStorageOps pg_storage_inspect_ops = {
		.read_page		= pg_read_page_nocache,
		.release_page	= pg_release_page,
		.prefetch		= pg_prefetch_page,
		.prefetch_range = pg_prefetch_range,
		.write_page		= pg_write_page,
		.new_page		= pg_new_page,
		.commit_page	= pg_commit_page,
		.extend			= pg_extend,
		.rerank			= NULL,
};

void
vs_pg_storage_init_inspect(VsPgStorage *s, Relation index)
{
	vs_pg_storage_init(s, index, NULL, DISTANCE_L2);
	s->base.ops = &pg_storage_inspect_ops;
}

/* ----------------------------------------------------------------
 * Initialization
 * ---------------------------------------------------------------- */

void
vs_pg_storage_init(
		VsPgStorage *s, Relation index, Relation rel, DistanceMetric metric)
{
	if (rel != NULL && RelationGetForm(rel)->relam == HEAP_TABLE_AM_OID)
		s->base.ops = &pg_storage_readstream_ops;
	else
		s->base.ops = &pg_storage_ops;
	s->index			= index;
	s->rel				= rel;
	s->snapshot			= NULL;
	s->build_mode		= false;
	s->cur_buf			= InvalidBuffer;
	s->xlog				= NULL;
	s->xlog_page		= NULL;
	s->metric			= metric;
	s->read_count		= 0;
	s->prefetch_nblocks = 0;
	/*
	 * Left NULL: every caller inits with rel = NULL, and rerank -- the only
	 * consumer -- returns early without a heap relation. It is resolved in
	 * vs_pg_storage_set_rel, which is where the heap arrives and therefore
	 * where rerank becomes possible.
	 */
	s->type_info = NULL;
}

void
vs_pg_storage_set_rel(VsPgStorage *s, Relation rel, Snapshot snapshot)
{
	s->rel		= rel;
	s->snapshot = snapshot;
	if (rel != NULL && RelationGetForm(rel)->relam == HEAP_TABLE_AM_OID)
		s->base.ops = &pg_storage_readstream_ops;

	/*
	 * Rerank reads the heap attribute, which has the indexed column's type.
	 * From the per-backend cache: this runs on the scan path, so the index
	 * has a metadata page and the cache is populated.
	 */
	if (rel != NULL)
		s->type_info = prism_cache_type_info(s->index);
}
