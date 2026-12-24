/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * distance_cost.c - Planner support functions for the distance operators
 *
 * The planner prices a function call at its pg_proc.procost, one flat number
 * whatever the arguments. For a vector distance that is badly wrong in two
 * ways: the work grows with the dimension, and a vector stored out of line
 * has to be detoasted before it can be read. A sequential scan that sorts by
 * distance is costed from these calls, while the index estimate (cost.c)
 * prices its own distances by dimension and storage, so the two estimates
 * were not comparable: with the vectors TOASTed the planner chose the
 * sequential scan even where the index was an order of magnitude cheaper.
 *
 * Each call is priced the way cost.c prices an exact distance in rerank: one
 * operator per PRISM_COST_DIMS_PER_OP dimensions, PRISM_COST_FETCH_DETOAST
 * times that when a column argument's values are stored out of line, and
 * never less than the one operator procost charged before. The answer
 * replaces procost, it does not add to it.
 *
 * The dimension comes from an argument's type modifier, which for vec32 and
 * vec16 is the dimension itself; one argument declaring it is enough. With
 * no type modifier on either argument (an unconstrained column, or a
 * parameter against an expression) there is nothing to go on and procost
 * is used as before. Storage is known only for a plain column of a base
 * relation, possibly behind a binary-compatible cast, and is checked for
 * each such argument whether or not it declares the dimension itself; any
 * other argument (a column of a subquery or view the planner could not
 * flatten, a function result) is priced as if inline. Two out-of-line
 * columns in one call (a self-join on distance) are charged the detoast
 * factor once, not twice.
 *
 * A user's ALTER FUNCTION ... COST on these functions now applies only to
 * the calls this function declines to price.
 *
 * Two entry points because the element size differs, and the no-statistics
 * fallback needs the vector's inline width to judge whether it would fit.
 */

#include <postgres.h>

#include <fmgr.h>
#include <nodes/nodeFuncs.h>
#include <nodes/supportnodes.h>
#include <optimizer/optimizer.h>

#include "cost.h"

/*
 * The (relation, column) a distance argument reads, when it is a plain
 * column of a base relation, possibly behind a binary-compatible cast
 * (v::vec16 on a vec16 column reads the same stored value). Sets *reloid
 * to InvalidOid otherwise. Returns the argument with any such casts
 * stripped, whose type modifier is then the one that survives the cast.
 */
static Node *
argument_column(PlannerInfo *root, Node *arg, Oid *reloid, AttrNumber *attnum)
{
	/* Assume no column until one is found. */
	*reloid = InvalidOid;
	*attnum = InvalidAttrNumber;

	/* Strip binary-compatible casts down to what they read. */
	while (IsA(arg, RelabelType))
		arg = (Node *)((RelabelType *)arg)->arg;

	/* Only a column reference can say where its values are stored. */
	if (root != NULL && IsA(arg, Var))
	{
		Var *var = (Var *)arg;

		/* A column of this query level, with a range-table entry. */
		if (var->varlevelsup == 0 && var->varattno > 0 && var->varno > 0 &&
			var->varno < root->simple_rel_array_size)
		{
			RangeTblEntry *rte = root->simple_rte_array[var->varno];

			/* ...of a table, not a subquery, function or join. */
			if (rte != NULL && rte->rtekind == RTE_RELATION)
			{
				*reloid = rte->relid;
				*attnum = var->varattno;
			}
		}
	}
	return arg;
}

static Datum
distance_support(Node *rawreq, Size element_size)
{
	/* Answer only cost requests; decline anything else the planner asks. */
	if (!IsA(rawreq, SupportRequestCost))
		PG_RETURN_POINTER(NULL);

	SupportRequestCost *req = (SupportRequestCost *)rawreq;
	List			   *args;

	/* Find the call's arguments: an operator (a <=> b) or a function call. */
	if (req->node == NULL)
		PG_RETURN_POINTER(NULL);
	if (IsA(req->node, OpExpr))
		args = ((OpExpr *)req->node)->args;
	else if (IsA(req->node, FuncExpr))
		args = ((FuncExpr *)req->node)->args;
	else
		PG_RETURN_POINTER(NULL);

	/*
	 * The dimension is the larger of the two arguments' type modifiers: they
	 * must match at run time, and one side is often a constant or parameter
	 * without one. Each column argument is then checked for out-of-line
	 * storage at that dimension, whether or not the column itself declares
	 * it. One TOASTed column is enough to apply the factor, so the check
	 * stops at the first.
	 */
	Oid		   reloids[2] = {InvalidOid, InvalidOid};
	AttrNumber attnums[2] = {InvalidAttrNumber, InvalidAttrNumber};
	int		   ncols	  = 0;
	int		   dim		  = 0;

	/* Collect the dimension and any column arguments. */
	foreach_ptr(Node, arg, args)
	{
		if (ncols == lengthof(reloids))
			break; /* distance functions take two arguments */

		/* Note the column this argument reads, if it reads one. */
		Node *col = argument_column(
				req->root, arg, &reloids[ncols], &attnums[ncols]);
		/* Its type modifier is the dimension, when it declares one. */
		int32 typmod = exprTypmod(col);

		if (typmod > dim)
			dim = typmod;
		/* Keep the column for the storage check below. */
		if (OidIsValid(reloids[ncols]))
			ncols++;
	}

	if (dim == 0)
		PG_RETURN_POINTER(NULL); /* nothing to go on: use procost */

	/* Base price: the exact-distance work at this dimension. */
	double per_call = PRISM_COST_EXACT_DISTANCE(dim);

	/* Raise it if any column argument is stored out of line. */
	for (int i = 0; i < ncols; i++)
	{
		if (vs_column_uses_toast(
					reloids[i],
					attnums[i],
					VS_VEC_INLINE_WIDTH(dim, element_size)))
		{
			per_call *= PRISM_COST_FETCH_DETOAST;
			break;
		}
	}

	/*
	 * Hand the price back, replacing procost. A tiny vector is still at least
	 * the one operator procost charged.
	 */
	req->per_tuple = Max(per_call, cpu_operator_cost);
	PG_RETURN_POINTER(req);
}

PG_FUNCTION_INFO_V1(vs_vec32_distance_support);

/* Support function for the vec32 distance functions: 4-byte elements. */
Datum
vs_vec32_distance_support(PG_FUNCTION_ARGS)
{
	return distance_support((Node *)PG_GETARG_POINTER(0), sizeof(float));
}

PG_FUNCTION_INFO_V1(vs_vec16_distance_support);

/* Support function for the vec16 distance functions: 2-byte elements. */
Datum
vs_vec16_distance_support(PG_FUNCTION_ARGS)
{
	return distance_support((Node *)PG_GETARG_POINTER(0), sizeof(int16));
}
