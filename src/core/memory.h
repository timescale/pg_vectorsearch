/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * memory.h - Memory abstraction interface
 *
 * Provides a unified interface for memory allocation that works in both
 * standalone mode (arena allocator) and PostgreSQL mode (palloc/pfree).
 *
 * Build configuration:
 * - Standalone: define VS_STANDALONE, compile memory_standalone.c
 * - PostgreSQL: no define needed, header-only (macros map to palloc)
 */

#ifndef VS_MEMORY_H
#define VS_MEMORY_H

#ifdef VS_STANDALONE
#include "standalone/memory_sa.h"
#else
#include "pg/memory_pg.h"
#endif

/* Helper for cleanup attribute (works in both modes) */
static inline void
vs_memctx_delete_ptr(VsMemCtx *ctx)
{
	if (*ctx)
		vs_memctx_delete(*ctx);
}

/*
 * Scoped context (RAII-style via cleanup attribute)
 *
 * Usage:
 *   void some_function(void) {
 *       VS_MEMCTX_SCOPE(work_ctx);
 *       VsMemCtx old = vs_memctx_switch(work_ctx);
 *       // allocations happen in work_ctx
 *       // ...
 *       vs_memctx_switch(old);
 *   }  // work_ctx automatically deleted here
 */
#ifdef VS_STANDALONE
#define VS_MEMCTX_SCOPE(name)                                      \
	VsMemCtx name __attribute__((cleanup(vs_memctx_delete_ptr))) = \
			vs_memctx_create(vs_current_memctx, #name)
#else
#define VS_MEMCTX_SCOPE(name)                                      \
	VsMemCtx name __attribute__((cleanup(vs_memctx_delete_ptr))) = \
			vs_memctx_create(CurrentMemoryContext, #name)
#endif

/*
 * Make room for `need` elements in a growing array and return it, which
 * may be a new address. The contents are kept. The array at least doubles
 * when it grows, so adding elements one at a time stays cheap. Its memory
 * belongs to memctx.
 */
static inline void *
vs_array_reserve(
		VsMemCtx  memctx,
		void	 *items,
		uint32_t *capacity,
		uint32_t  need,
		size_t	  elem_size)
{
	if (need <= *capacity)
		return items;

	uint32_t grown = *capacity * 2;

	if (grown < need)
		grown = need;

	/* A reallocation in standalone takes from the current context. */
	VsMemCtx caller_ctx = vs_memctx_switch(memctx);

	items = items == NULL ? vs_alloc((size_t)grown * elem_size)
						  : vs_realloc(items, (size_t)grown * elem_size);
	vs_memctx_switch(caller_ctx);

	*capacity = grown;
	return items;
}

#endif /* VS_MEMORY_H */
