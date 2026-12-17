/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * api.c - Public C API for standalone pg_vectorsearch library
 *
 * Thin wrapper around PrismIndex (standalone/index.h) and PrismQueryCtx
 * (standalone/query.h). The handle bundles both so callers get a
 * single opaque pointer.
 *
 * A top-level memory context owns the handle. The index and query
 * context create their own child contexts internally.
 */

#include <string.h>

#include "core/memory.h"
#include "index/query_scan.h"
#include "standalone/api.h"
#include "standalone/index.h"
#include "standalone/query.h"

struct VsHandle
{
	VsMemCtx	   memctx; /* top-level context, owns everything */
	PrismIndex	  *idx;
	PrismQueryCtx *qctx;
};

/* ----------------------------------------------------------------
 * Parse helpers
 * ---------------------------------------------------------------- */

static DistanceMetric
parse_metric(const char *s)
{
	if (s == NULL)
		return DISTANCE_L2;
	if (strcmp(s, "angular") == 0 || strcmp(s, "cosine") == 0)
		return DISTANCE_COSINE;
	return DISTANCE_L2;
}

static PrismCentroidFormat
parse_centroid_fmt(const char *s)
{
	if (s == NULL)
		return PRISM_CENTROID_FMT_RABITQ;
	if (strcmp(s, "float32") == 0)
		return PRISM_CENTROID_FMT_FLOAT;
	if (strcmp(s, "float16") == 0)
		return PRISM_CENTROID_FMT_HALF;
	if (strcmp(s, "fastscan") == 0)
		return PRISM_CENTROID_FMT_FASTSCAN;
	return PRISM_CENTROID_FMT_RABITQ;
}

/* "float32" or "float16"; NULL means the default, float16. */
static PrismPostingReferenceFormat
parse_posting_reference_format(const char *s)
{
	if (s != NULL && strcmp(s, "float32") == 0)
		return PRISM_POSTING_REFERENCE_FLOAT32;
	return PRISM_POSTING_REFERENCE_FLOAT16;
}

static PrismPostingFormat
parse_posting_fmt(const char *s)
{
	if (s != NULL && strcmp(s, "flat") == 0)
		return PRISM_POSTING_FMT_FLAT;
	return PRISM_POSTING_FMT_PAGES; /* default: pages (matches PG on-disk) */
}

static VsDistanceMode
parse_distance_mode(const char *s)
{
	if (s != NULL && strcmp(s, "symmetric") == 0)
		return VS_DISTANCE_MODE_SYMMETRIC;
	return VS_DISTANCE_MODE_ASYMMETRIC;
}

/* ----------------------------------------------------------------
 * API
 * ---------------------------------------------------------------- */

VsHandle *
vs_handle_create(
		Vec32Source	   *src,
		uint32_t		nlist,
		uint32_t		fan_out,
		const char	   *metric,
		const char	   *centroid_fmt,
		const char	   *posting_fmt,
		uint32_t		km_nredo,
		uint32_t		km_max_iter,
		double			soar_lambda,
		double			boundary_epsilon,
		int				fastscan,
		const char	   *posting_reference_format,
		int32_t			nworkers,
		uint32_t		max_k,
		uint32_t		max_nprobe,
		PrismBuildInfo *info)
{
	/* A child of the current context if there is one, as under the CLI.
	 * Python ctypes callers set none, so there the handle is a root. */
	VsMemCtx memctx	 = vs_memctx_create(NULL, "vs_handle");
	VsMemCtx old_ctx = vs_memctx_switch(memctx);

	PrismCentroidFormat fmt = parse_centroid_fmt(centroid_fmt);

	PrismIndexConfig config = {
			.nlist			  = nlist,
			.fan_out		  = fan_out,
			.centroid_fmt	  = fmt,
			.metric			  = parse_metric(metric),
			.km_nredo		  = km_nredo,
			.km_max_iter	  = km_max_iter,
			.soar_lambda	  = soar_lambda,
			.boundary_epsilon = boundary_epsilon,
			.fastscan		  = fastscan,
			.ref_format		  = parse_posting_reference_format(
					  posting_reference_format),
			.nworkers	   = nworkers,
			.encode_rabitq = true,
			.posting_fmt   = parse_posting_fmt(posting_fmt),
	};

	PrismBuildStats build_stats;
	PrismIndex	   *idx = prism_index_build(src, &config, &build_stats);
	if (idx == NULL)
	{
		vs_memctx_switch(old_ctx);
		vs_memctx_delete(memctx);
		return NULL;
	}

	/* Fill build stats if requested */
	if (info != NULL)
	{
		info->stats					   = build_stats;
		info->nlist					   = idx->nlist;
		info->nlevels				   = idx->base.nlevels;
		info->nvecs					   = idx->nvecs;
		info->posting_reference_format = prism_posting_reference_format_name(
				idx->base.ref_format);
		info->max_cluster = 0;
		info->min_cluster = UINT32_MAX;
		for (uint32_t c = 0; c < idx->nlist; c++)
		{
			uint32_t sz = idx->clusters[c].count;
			if (sz > info->max_cluster)
				info->max_cluster = sz;
			if (sz < info->min_cluster)
				info->min_cluster = sz;
		}
		if (idx->nlist == 0)
		{
			/* No centroids, so there is nothing to estimate from. */
			info->min_cluster = 0;
		}
		else if (info->max_cluster == 0)
		{
			/* Pages mode skips cluster list construction —
			 * fall back to estimates */
			info->max_cluster = (idx->nvecs + idx->nlist - 1) / idx->nlist;
			info->min_cluster = idx->nvecs / idx->nlist;
		}
	}

	/* 0 nprobe is the same auto rule the bench and the extension use.
	 * The context is sized once, to the query this handle will run. */
	if (max_k == 0)
		max_k = 1;
	if (max_nprobe == 0)
		max_nprobe = prism_auto_nprobe(idx->nlist);

	PrismQueryCtx *qctx = prism_query_ctx_create(idx, max_k, max_nprobe);
	if (qctx == NULL)
	{
		prism_index_destroy(idx);
		vs_memctx_switch(old_ctx);
		vs_memctx_delete(memctx);
		return NULL;
	}

	VsHandle *handle = vs_alloc(sizeof(VsHandle));
	handle->memctx	 = memctx;
	handle->idx		 = idx;
	handle->qctx	 = qctx;

	vs_memctx_switch(old_ctx);

	return handle;
}

VsHandle *
vs_handle_create_from_array(
		const float	   *vectors,
		uint32_t		nvecs,
		uint32_t		dim,
		uint32_t		nlist,
		uint32_t		fan_out,
		const char	   *metric,
		const char	   *centroid_fmt,
		const char	   *posting_fmt,
		uint32_t		km_nredo,
		uint32_t		km_max_iter,
		double			soar_lambda,
		double			boundary_epsilon,
		int				fastscan,
		const char	   *posting_reference_format,
		int32_t			nworkers,
		uint32_t		max_k,
		uint32_t		max_nprobe,
		PrismBuildInfo *info)
{
	VsArraySource array_src;
	vs_array_source_init(&array_src, vectors, nvecs, dim);
	return vs_handle_create(
			&array_src.base,
			nlist,
			fan_out,
			metric,
			centroid_fmt,
			posting_fmt,
			km_nredo,
			km_max_iter,
			soar_lambda,
			boundary_epsilon,
			fastscan,
			posting_reference_format,
			nworkers,
			max_k,
			max_nprobe,
			info);
}

uint32_t
vs_handle_query(
		VsHandle	*handle,
		const float *query,
		uint32_t	 k,
		uint32_t	 nprobe,
		const char	*distance_mode,
		bool		 rerank,
		uint32_t	*result_ids)
{
	if (handle == NULL)
		return 0;

	VsDistanceMode mode = parse_distance_mode(distance_mode);

	return prism_query_exec(
			handle->qctx, query, k, nprobe, mode, rerank, result_ids);
}

bool
vs_handle_query_pullable(const VsHandle *handle)
{
	return handle != NULL && prism_query_ctx_pullable(handle->qctx);
}

bool
vs_handle_query_begin(
		VsHandle	*handle,
		const float *query,
		uint32_t	 k,
		uint32_t	 nprobe,
		const char	*distance_mode,
		bool		 rerank)
{
	if (handle == NULL)
		return false;

	VsDistanceMode mode = parse_distance_mode(distance_mode);

	return prism_query_ctx_begin(handle->qctx, query, k, nprobe, mode, rerank);
}

bool
vs_handle_query_next(VsHandle *handle, uint32_t *result_id)
{
	return prism_query_ctx_next(handle->qctx, result_id);
}

void
vs_handle_query_end(VsHandle *handle)
{
	prism_query_ctx_end(handle->qctx);
}

uint64_t
vs_handle_last_routing_ns(const VsHandle *handle)
{
	return handle != NULL ? prism_query_ctx_last_routing_ns(handle->qctx) : 0;
}

size_t
vs_handle_query_memory(const VsHandle *handle)
{
	return handle != NULL ? prism_query_ctx_memory(handle->qctx) : 0;
}

void
vs_handle_destroy(VsHandle *handle)
{
	if (handle == NULL)
		return;

	/* Destroy query ctx and index first (they manage their own
	 * child contexts), then delete the top-level context which
	 * frees the handle itself. */
	prism_query_ctx_destroy(handle->qctx);
	prism_index_destroy(handle->idx);

	VsMemCtx memctx = handle->memctx;
	vs_memctx_delete(memctx);
}
