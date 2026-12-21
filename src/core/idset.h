/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * idset.h - Minimal open-addressing set of uint64 ids
 *
 * Membership tracking for per-query scratch use: linear probing over a
 * power-of-two slot array, no deletion, no resizing. Callers size the
 * set once for the expected population; the load factor stays at or
 * below one half, keeping probe chains short.
 *
 * Id 0 doubles as the empty-slot marker, so a literal id 0 is tracked
 * in a dedicated flag instead of a slot. Posting-encoded TIDs are
 * never 0 (block 0 is the metapage), so the flag is idle on the scan
 * paths and exists for generic callers.
 *
 * Used by both standalone and PG builds.
 */
#ifndef VS_CORE_IDSET_H
#define VS_CORE_IDSET_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "core/log.h"
#include "core/memory.h"

/*
 * 2^64 divided by the golden ratio, rounded to odd (the splitmix64
 * increment). Multiplying by it scatters consecutive or structured
 * ids across the high bits, and the top bits of the product pick the
 * slot (Fibonacci hashing). The low bits would not do: bit i of the
 * product depends only on bits 0..i of the id, and a posting-encoded
 * TID keeps its tuple offset in the low 16.
 */
#define VS_HASH_GOLDEN_GAMMA 0x9E3779B97F4A7C15ULL

typedef struct VsIdSet
{
	uint64_t *slots;
	uint32_t  mask;	 /* nslots - 1; nslots is a power of two */
	uint32_t  shift; /* 64 - log2(nslots) */
	bool	  has_zero;
} VsIdSet;

/*
 * Slots a set of up to `expected` distinct ids needs: a power of two
 * that keeps the load factor at one half or less. Populations needing
 * more than the 2^31 slot ceiling (2^30 ids -- a 24+ GB candidate buffer
 * upstream) are rejected outright rather than proceeding undersized.
 */
static inline uint32_t
vs_idset_slots_for(uint32_t expected)
{
	uint64_t want	= (uint64_t)expected * 2;
	uint32_t nslots = 2;

	if (expected > (1u << 30))
		vs_error("id set population %u exceeds the slot ceiling", expected);

	while ((uint64_t)nslots < want)
		nslots <<= 1;
	return nslots;
}

/*
 * Make an empty set over the caller's `slots`, which the caller keeps
 * and may hand to a later set. `nslots` comes from vs_idset_slots_for.
 * The set neither resizes nor tracks its population: inserting more
 * than nslots distinct ids would probe forever, so the caller's bound
 * must hold.
 */
static inline void
vs_idset_init_slots(VsIdSet *set, uint64_t *slots, uint32_t nslots)
{
	memset(slots, 0, (size_t)nslots * sizeof(uint64_t));
	set->slots	  = slots;
	set->mask	  = nslots - 1;
	set->shift	  = 64 - (uint32_t)__builtin_ctz(nslots);
	set->has_zero = false;
}

/* Make an empty set for up to `expected` distinct ids. */
static inline void
vs_idset_init(VsIdSet *set, uint32_t expected)
{
	uint32_t nslots = vs_idset_slots_for(expected);

	vs_idset_init_slots(
			set, vs_alloc((size_t)nslots * sizeof(uint64_t)), nslots);
}

/* Find a nonzero id or the slot where it belongs. */
static inline uint32_t
vs_idset_find_slot(const VsIdSet *set, uint64_t id)
{
	uint32_t slot = (uint32_t)((id * VS_HASH_GOLDEN_GAMMA) >> set->shift);
	while (set->slots[slot] != 0 && set->slots[slot] != id)
		slot = (slot + 1) & set->mask;
	return slot;
}

static inline bool
vs_idset_contains(const VsIdSet *set, uint64_t id)
{
	return id == 0 ? set->has_zero
				   : set->slots[vs_idset_find_slot(set, id)] == id;
}

/* Return true if the id was newly added. */
static inline bool
vs_idset_test_add(VsIdSet *set, uint64_t id)
{
	if (id == 0)
	{
		if (set->has_zero)
			return false;
		set->has_zero = true;
		return true;
	}

	uint32_t slot = vs_idset_find_slot(set, id);
	if (set->slots[slot] == id)
		return false;
	set->slots[slot] = id;
	return true;
}

/* Free a set made by vs_idset_init. */
static inline void
vs_idset_cleanup(VsIdSet *set)
{
	if (set->slots != NULL)
	{
		vs_free(set->slots);
		set->slots = NULL;
	}
}

#endif /* VS_CORE_IDSET_H */
