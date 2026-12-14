/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * rng.h - Small seeded random number generator
 *
 * For sampling decisions that need cheap, repeatable draws in both the
 * PostgreSQL and the standalone build, not statistical quality or secrecy.
 */
#ifndef VS_CORE_RNG_H
#define VS_CORE_RNG_H

#include <stdint.h>

/* splitmix64: a few operations per draw, and any seed is a valid state. */
static inline uint64_t
vs_splitmix64_next(uint64_t *state)
{
	uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
	z		   = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
	z		   = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
	return z ^ (z >> 31);
}

#endif /* VS_CORE_RNG_H */
