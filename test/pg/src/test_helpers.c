/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_helpers.c - test-only SQL entry points
 *
 * Built as its own always-built module, never part of the extension:
 * regression tests that need extra introspection CREATE their SQL
 * functions against this library explicitly and drop them afterward,
 * so the extension itself ships no test surface.
 *
 * The extension's own library must already be loaded in the backend
 * before this module is (any call of an extension C function does
 * that): these functions resolve symbols the extension library
 * exports, and PostgreSQL loads modules with RTLD_NOW.
 */

#include <postgres.h>

#include <access/generic_xlog.h>
#include <access/relation.h>
#include <access/tableam.h>
#include <catalog/pg_am_d.h>
#include <commands/defrem.h>
#include <fmgr.h>
#include <funcapi.h>
#include <storage/bufmgr.h>
#include <utils/inval.h>
#include <utils/snapmgr.h>
#include <utils/tuplestore.h>

#include "index/centroid_page.h"
#include "index/posting_page.h"
#include "index/stage.h"
#include "pg/amcache.h"
#include "pg/bufstorage.h"
#include "pg/meta.h"

PG_MODULE_MAGIC;

/* Open a relation, erroring unless it is a prism index. */
static Relation
open_prism_index(Oid relid, LOCKMODE lockmode)
{
	Relation index = relation_open(relid, lockmode);

	if (index->rd_rel->relam != get_am_oid("prism", false))
	{
		relation_close(index, lockmode);
		ereport(ERROR,
				(errcode(ERRCODE_WRONG_OBJECT_TYPE),
				 errmsg("\"%s\" is not a prism index",
						RelationGetRelationName(index))));
	}
	return index;
}

/*
 * One row per cached RaBitQ rotation matrix in this backend's params
 * cache: (dim, refcount, usage). See prism_rabitq_cache_stats().
 */
PG_FUNCTION_INFO_V1(vs_test_rabitq_params_cache);

Datum
vs_test_rabitq_params_cache(PG_FUNCTION_ARGS)
{
	ReturnSetInfo		*rsinfo = (ReturnSetInfo *)fcinfo->resultinfo;
	PrismRabitqCacheStat stats[64];
	int					 n;

	InitMaterializedSRF(fcinfo, 0);

	n = prism_rabitq_cache_stats(stats, lengthof(stats));
	for (int i = 0; i < n; i++)
	{
		Datum values[3];
		bool  nulls[3] = {false, false, false};

		values[0] = Int32GetDatum(stats[i].dim);
		values[1] = Int32GetDatum(stats[i].refcount);
		values[2] = Float8GetDatum(stats[i].usage);
		tuplestore_putvalues(
				rsinfo->setResult, rsinfo->setDesc, values, nulls);
	}

	PG_RETURN_VOID();
}

/*
 * Reset the backend's params cache to its initial state; returns the
 * number of entries dropped. Errors if any entry is checked out. Lets
 * a test section start from an empty cache without reconnecting.
 */
PG_FUNCTION_INFO_V1(vs_test_rabitq_cache_clear);

Datum
vs_test_rabitq_cache_clear(PG_FUNCTION_ARGS)
{
	PG_RETURN_INT32(prism_rabitq_cache_clear());
}

/*
 * Append an empty, level-0 centroid page to the end of the given index
 * relation, mirroring the on-disk shape a posting-list split leaves when it
 * has to grow the centroid tree but finds no room on the level-0 page: it
 * extends the relation for the new centroid page, landing it past every
 * existing posting page (see posting_split.c's `!appended` branch). Lets a
 * regression test exercise that shape -- and what reads the index afterward
 * -- directly, without forcing enough real splits to overflow a page for
 * real. Returns the new page's block number.
 */
PG_FUNCTION_INFO_V1(vs_test_append_centroid_page);

Datum
vs_test_append_centroid_page(PG_FUNCTION_ARGS)
{
	/* This extends whatever relation it's handed -- passing a heap table by
	 * mistake would silently append a garbage page to it instead of erroring
	 * out, since neither relation_open nor vs_pg_storage_init care what kind
	 * of relation they're given. */
	Relation index =
			open_prism_index(PG_GETARG_OID(0), ShareUpdateExclusiveLock);

	VsPgStorage storage;
	vs_pg_storage_init(&storage, index, NULL, DISTANCE_L2);

	BlockNumber blkno;
	Page		page = vs_storage_new_page(&storage.base, &blkno);
	prism_centroid_page_init_fmt(page, 0, PRISM_CENTROID_FMT_RABITQ);
	vs_storage_commit_page(&storage.base, blkno);

	relation_close(index, ShareUpdateExclusiveLock);

	PG_RETURN_INT32((int32)blkno);
}

/* Inspect the original heap TID after HOT pruning. */
PG_FUNCTION_INFO_V1(vs_test_heap_tid_redirected);

Datum
vs_test_heap_tid_redirected(PG_FUNCTION_ARGS)
{
	Relation heap = relation_open(PG_GETARG_OID(0), AccessShareLock);
	if (heap->rd_rel->relam != HEAP_TABLE_AM_OID)
	{
		relation_close(heap, AccessShareLock);
		ereport(ERROR,
				(errcode(ERRCODE_WRONG_OBJECT_TYPE),
				 errmsg("relation is not a heap table")));
	}

	const ItemPointerData *tid = PG_GETARG_ITEMPOINTER(1);
	Buffer buf = ReadBuffer(heap, ItemPointerGetBlockNumber(tid));
	LockBuffer(buf, BUFFER_LOCK_SHARE);
	Page		 page		= BufferGetPage(buf);
	OffsetNumber off		= ItemPointerGetOffsetNumber(tid);
	bool		 redirected = off >= FirstOffsetNumber &&
					  off <= PageGetMaxOffsetNumber(page) &&
					  ItemIdIsRedirected(PageGetItemId(page, off));
	UnlockReleaseBuffer(buf);
	relation_close(heap, AccessShareLock);
	PG_RETURN_BOOL(redirected);
}

/*
 * The raw magic on an index's metapage, read without validating it, so a
 * test can pin the format each dimension is written in.
 */
PG_FUNCTION_INFO_V1(vs_test_meta_magic);

Datum
vs_test_meta_magic(PG_FUNCTION_ARGS)
{
	Relation index = open_prism_index(PG_GETARG_OID(0), AccessShareLock);
	Buffer	 buf   = ReadBuffer(index, PRISM_META_PAGE_BLKNO);

	LockBuffer(buf, BUFFER_LOCK_SHARE);
	const PrismMetaPage *meta = (const PrismMetaPage *)PageGetSpecialPointer(
			BufferGetPage(buf));
	uint32_t magic = meta->magic;
	UnlockReleaseBuffer(buf);

	relation_close(index, AccessShareLock);

	PG_RETURN_INT64((int64)magic);
}

/* The metapage flags, read without validating them. */
PG_FUNCTION_INFO_V1(vs_test_meta_flags);

Datum
vs_test_meta_flags(PG_FUNCTION_ARGS)
{
	Relation index = open_prism_index(PG_GETARG_OID(0), AccessShareLock);
	Buffer	 buf   = ReadBuffer(index, PRISM_META_PAGE_BLKNO);

	LockBuffer(buf, BUFFER_LOCK_SHARE);
	const PrismMetaPage *meta = (const PrismMetaPage *)PageGetSpecialPointer(
			BufferGetPage(buf));
	uint8_t flags = meta->flags;
	UnlockReleaseBuffer(buf);

	relation_close(index, AccessShareLock);

	PG_RETURN_INT32((int32)flags);
}

/*
 * Overwrite the metapage flags, so a test can present an index as written by
 * a newer version. Invalidates the relcache entry so backends re-read it.
 */
PG_FUNCTION_INFO_V1(vs_test_set_meta_flags);

Datum
vs_test_set_meta_flags(PG_FUNCTION_ARGS)
{
	Relation index =
			open_prism_index(PG_GETARG_OID(0), ShareUpdateExclusiveLock);
	int32 flags = PG_GETARG_INT32(1);

	GenericXLogState *state = GenericXLogStart(index);
	Buffer			  buf	= ReadBuffer(index, PRISM_META_PAGE_BLKNO);

	LockBuffer(buf, BUFFER_LOCK_EXCLUSIVE);
	Page page = GenericXLogRegisterBuffer(state, buf, GENERIC_XLOG_FULL_IMAGE);
	((PrismMetaPage *)PageGetSpecialPointer(page))->flags = (uint8_t)flags;
	GenericXLogFinish(state);
	UnlockReleaseBuffer(buf);

	CacheInvalidateRelcache(index);
	relation_close(index, ShareUpdateExclusiveLock);

	PG_RETURN_VOID();
}

/* A stage that returns every row of a table. */
typedef struct TableStage
{
	PrismStage	base;
	PrismTuple *tuples;
	uint32_t	ntuples;
	uint32_t	next;
} TableStage;

static PrismTuple *
table_stage_take(PrismStage *stage)
{
	TableStage *table = (TableStage *)stage;

	if (table->next == table->ntuples)
		return NULL;
	return &table->tuples[table->next++];
}

static const PrismStageOps table_stage_ops = {.take = table_stage_take};

/*
 * Start to rerank the rows of a table, and end after at most the given
 * number of them. Returns how many came. A buffer that was read ahead and
 * is still pinned at the end makes PostgreSQL print a warning.
 */
PG_FUNCTION_INFO_V1(vs_test_rerank_some);

Datum
vs_test_rerank_some(PG_FUNCTION_ARGS)
{
	Relation  index = open_prism_index(PG_GETARG_OID(0), AccessShareLock);
	Relation  heap = relation_open(index->rd_index->indrelid, AccessShareLock);
	int32	  limit	   = PG_GETARG_INT32(1);
	Snapshot  snapshot = GetActiveSnapshot();
	Dimension dim =
			(Dimension)TupleDescAttr(RelationGetDescr(index), 0)->atttypmod;
	uint32_t   capacity = 1024;
	TableStage stage	= {.base.ops = &table_stage_ops};

	stage.tuples = palloc(capacity * sizeof(PrismTuple));

	TupleTableSlot *slot = table_slot_create(heap, NULL);
#if PG_VERSION_NUM >= 190000
	TableScanDesc scan = table_beginscan(heap, snapshot, 0, NULL, SO_NONE);
#else
	TableScanDesc scan = table_beginscan(heap, snapshot, 0, NULL);
#endif

	while (table_scan_getnextslot(scan, ForwardScanDirection, slot))
	{
		if (stage.ntuples == capacity)
		{
			capacity *= 2;
			stage.tuples =
					repalloc(stage.tuples, capacity * sizeof(PrismTuple));
		}
		stage.tuples[stage.ntuples++] = (PrismTuple){
				.id	   = prism_posting_encode_tid(&slot->tts_tid),
				.error = 1.0f,
		};
	}
	table_endscan(scan);
	ExecDropSingleTupleTableSlot(slot);

	VsPgStorage storage;
	vs_pg_storage_init(&storage, index, NULL, DISTANCE_L2);
	vs_pg_storage_set_rel(&storage, heap, snapshot);

	float	 *query = palloc0(dim * sizeof(float));
	VsRerank *rerank =
			vs_storage_rerank_begin(&storage.base, query, dim, &stage.base);
	int32 n = 0;

	while (n < limit && vs_storage_rerank_next(rerank) != NULL)
		n++;
	vs_storage_rerank_end(rerank);

	relation_close(heap, AccessShareLock);
	relation_close(index, AccessShareLock);

	PG_RETURN_INT32(n);
}
