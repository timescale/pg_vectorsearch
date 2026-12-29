/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * stage_reranking.h - Computes the exact distance of tuples
 *
 * The tuples from the stage below have estimated distances. Reranking
 * replaces them with exact ones, computed from the full vectors.
 *
 * The vectors are cheapest to fetch in the order in which they are stored,
 * so the stage takes all tuples from below before it fetches any. The
 * tuples stay where they are, and the stage only keeps pointers to them.
 * It returns them in no particular order.
 */

#ifndef PRISM_STAGE_RERANKING_H
#define PRISM_STAGE_RERANKING_H

#include "index/stage.h"

typedef struct PrismReranking
{
	PrismStage base;

	/* The reranked tuples, filled by the first take */
	bool		 reranked;
	PrismTuple **tuples;
	uint32_t	 capacity;
	uint32_t	 ntuples;
	uint32_t	 next;
} PrismReranking;

void prism_reranking_init(
		PrismReranking *reranking, PrismExecState *estate, PrismStage *child);

#endif /* PRISM_STAGE_RERANKING_H */
