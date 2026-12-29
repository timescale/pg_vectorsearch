/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * stage.h - The interface of a scan stage
 *
 * A scan is a chain of stages, and each stage does one step of the work
 * on the tuples that pass through it. One stage can, for example, pick the
 * tuples worth looking at, and the next compute their exact distances.
 *
 * Tuples are pulled through the chain one at a time. Whoever wants a tuple
 * asks the last stage, and a stage asks the one below it when it needs
 * more to work on. Since every stage has the same interface, a stage does
 * not need to know which one is below it.
 */

#ifndef PRISM_STAGE_H
#define PRISM_STAGE_H

#include "algo/topk.h"

typedef struct PrismStage PrismStage;

typedef struct PrismStageOps
{
	/*
	 * Return the next tuple, or NULL when there are no more.
	 *
	 * The tuple is not a copy. It belongs to the candidate store, which
	 * keeps it in place until the stages are reset for the next query. The
	 * caller may hold on to the pointer until then, and may change the
	 * distance and the error of the tuple, but not its id.
	 */
	PrismTuple *(*take)(PrismStage *stage);

	/* Drop all tuples, so that the stage can be used for a new query. */
	void (*reset)(PrismStage *stage);
} PrismStageOps;

/* The first member of every stage's own struct. */
struct PrismStage
{
	const PrismStageOps *ops;
};

static inline PrismTuple *
prism_stage_take(PrismStage *stage)
{
	return stage->ops->take(stage);
}

static inline void
prism_stage_reset(PrismStage *stage)
{
	stage->ops->reset(stage);
}

#endif /* PRISM_STAGE_H */
