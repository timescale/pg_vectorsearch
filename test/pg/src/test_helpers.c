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
#include <catalog/pg_am_d.h>
#include <commands/defrem.h>
#include <fmgr.h>
#include <funcapi.h>
#include <lib/stringinfo.h>
#include <storage/bufmgr.h>
#include <utils/builtins.h>
#include <utils/inval.h>
#include <utils/lsyscache.h>
#include <utils/tuplestore.h>

#include "index/centroid_page.h"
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

/*
 * Decode raw wire bytes with a type's binary input function, the way binary
 * COPY and binary parameters do, so a test can feed values no client would
 * send. recv_as(bytes, type) returns the received value re-encoded by the
 * type's binary output function, so a round trip can be compared bit for
 * bit. Like the server, it errors if the input function leaves bytes unread.
 */
PG_FUNCTION_INFO_V1(vs_test_recv_as);

Datum
vs_test_recv_as(PG_FUNCTION_ARGS)
{
	bytea		  *raw	   = PG_GETARG_BYTEA_PP(0);
	Oid			   typid   = PG_GETARG_OID(1);
	int32		   typmod  = PG_GETARG_INT32(2);
	Oid			   recvfn  = InvalidOid;
	Oid			   ioparam = InvalidOid;
	Oid			   sendfn  = InvalidOid;
	bool		   varlena = false;
	StringInfoData buf;

	getTypeBinaryInputInfo(typid, &recvfn, &ioparam);
	getTypeBinaryOutputInfo(typid, &sendfn, &varlena);

	initStringInfo(&buf);
	appendBinaryStringInfo(&buf, VARDATA_ANY(raw), VARSIZE_ANY_EXHDR(raw));
	Datum value = OidReceiveFunctionCall(recvfn, &buf, ioparam, typmod);
	if (buf.cursor != buf.len)
		ereport(ERROR,
				(errcode(ERRCODE_INVALID_BINARY_REPRESENTATION),
				 errmsg("incorrect binary data format")));

	PG_RETURN_BYTEA_P(OidSendFunctionCall(sendfn, value));
}
