/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * distance_sort.h - Insertion sort for small arrays of distances
 */

#ifndef VS_DISTANCE_SORT_H
#define VS_DISTANCE_SORT_H

#include "core/types.h"

/* Sort distances in ascending order, preserving ties and any paired ids. */
static inline void
vs_distance_insertion_sort(Distance *dists, uint32_t *ids, uint32_t n)
{
	for (uint32_t i = 1; i < n; i++)
	{
		Distance d	= dists[i];
		uint32_t id = ids != NULL ? ids[i] : 0;
		uint32_t j	= i;

		while (j > 0 && dists[j - 1] > d)
		{
			dists[j] = dists[j - 1];
			if (ids != NULL)
				ids[j] = ids[j - 1];
			j--;
		}
		dists[j] = d;
		if (ids != NULL)
			ids[j] = id;
	}
}

#endif /* VS_DISTANCE_SORT_H */
