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
 * The chain is built when a query starts. The init function of a stage
 * takes the settings of that stage. From then on, every stage is used
 * through the functions below, whatever kind of stage it is.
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
	/* Get ready to return tuples from the start. */
	void (*begin)(PrismStage *stage);

	/*
	 * Return the next tuple, or NULL when there are no more. The tuple is
	 * valid until the next call on the stage.
	 */
	const PrismTuple *(*take)(PrismStage *stage);
} PrismStageOps;

/* The first member of every stage's own struct. */
struct PrismStage
{
	const PrismStageOps *ops;
};

static inline void
prism_stage_begin(PrismStage *stage)
{
	stage->ops->begin(stage);
}

static inline const PrismTuple *
prism_stage_take(PrismStage *stage)
{
	return stage->ops->take(stage);
}

#endif /* PRISM_STAGE_H */
