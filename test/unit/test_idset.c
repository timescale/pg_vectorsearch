/*
 * Copyright (c) 2026 Tiger Data, Inc.
 * Licensed under the PostgreSQL License. See LICENSE for details.
 *
 * test_idset.c - Unit tests for the open-addressing id set
 *
 * Tests cover:
 * - Add/membership semantics (test_add returns newly-added)
 * - Id 0 handling via the dedicated flag
 * - Collision chains at the sizing bound (load factor <= 1/2)
 * - Structured id patterns (posting-encoded TIDs)
 * - Short probe chains for TIDs that share a tuple offset
 */

#include "core/idset.h"
#include "vs_test.h"

TEST_GROUP(IdSet);
TEST_MEMCTX_FIXTURE();

TEST(idset_add_and_membership)
{
	VsIdSet set;
	vs_idset_init(&set, 8);

	ASSERT_TRUE(vs_idset_test_add(&set, 42), "first add is new");
	ASSERT_TRUE(!vs_idset_test_add(&set, 42), "second add is a member");
	ASSERT_TRUE(vs_idset_test_add(&set, 43), "distinct id is new");
	ASSERT_TRUE(!vs_idset_test_add(&set, 43), "and then a member");

	vs_idset_cleanup(&set);
}

TEST(idset_zero_id)
{
	VsIdSet set;
	vs_idset_init(&set, 4);

	ASSERT_TRUE(vs_idset_test_add(&set, 0), "id 0 is new");
	ASSERT_TRUE(!vs_idset_test_add(&set, 0), "id 0 becomes a member");
	ASSERT_TRUE(vs_idset_test_add(&set, 1), "id 1 unaffected by id 0");

	vs_idset_cleanup(&set);
}

TEST(idset_full_population)
{
	/* Fill to the sizing bound: every id distinct, then every id a
	 * duplicate, across a range wide enough to force probe chains. */
	const uint32_t n = 1000;

	VsIdSet set;
	vs_idset_init(&set, n);

	for (uint32_t i = 0; i < n; i++)
	{
		/* Posting-encoded shape: (block << 16) | offset */
		uint64_t id = ((uint64_t)(i / 3) << 16) | ((i % 3) + 1);
		/* Populating: every id here is new, and the second pass below
		 * is what reads the result. */
		(void)vs_idset_test_add(&set, id);
	}
	uint32_t dups = 0;
	for (uint32_t i = 0; i < n; i++)
	{
		uint64_t id = ((uint64_t)(i / 3) << 16) | ((i % 3) + 1);
		if (!vs_idset_test_add(&set, id))
			dups++;
	}
	ASSERT_EQ(n, dups, "every re-add reports membership");

	vs_idset_cleanup(&set);
}

TEST(idset_shared_offset_spreads)
{
	/* TIDs that share a tuple offset differ only above bit 16. Their
	 * slots must still spread, or every insert probes past all the ids
	 * before it. The longest run of occupied slots bounds any probe. */
	const uint32_t n = 4096;

	VsIdSet set;
	vs_idset_init(&set, n);

	for (uint32_t b = 1; b <= n; b++)
		(void)vs_idset_test_add(&set, ((uint64_t)b << 16) | 1);

	/* Two passes over the slots, so a run that wraps is measured whole. */
	uint32_t nslots	 = set.mask + 1;
	uint32_t longest = 0;
	uint32_t run	 = 0;
	for (uint32_t i = 0; i < 2 * nslots; i++)
	{
		if (set.slots[i & set.mask] == 0)
			run = 0;
		else if (++run > longest)
			longest = run;
	}
	ASSERT_TRUE(longest <= 32, "ids sharing an offset land in short runs");

	vs_idset_cleanup(&set);
}

TEST(idset_slots_for_keeps_half_load)
{
	ASSERT_EQ(2, vs_idset_slots_for(0), "smallest set");
	ASSERT_EQ(2, vs_idset_slots_for(1), "one id");
	ASSERT_EQ(16, vs_idset_slots_for(8), "exactly twice a power of two");
	ASSERT_EQ(32, vs_idset_slots_for(9), "rounds up");
}

TEST(idset_over_caller_slots_starts_empty)
{
	uint64_t slots[32];
	VsIdSet	 set;

	vs_idset_init_slots(&set, slots, 32);
	for (uint64_t id = 0; id < 16; id++)
		ASSERT_TRUE(vs_idset_test_add(&set, id), "new in the first set");

	/* A smaller set over the same slots sees none of them. */
	vs_idset_init_slots(&set, slots, 8);
	for (uint64_t id = 0; id < 4; id++)
		ASSERT_TRUE(vs_idset_test_add(&set, id), "new in the second set");
	ASSERT_TRUE(!vs_idset_test_add(&set, 0), "id 0 is now a member");
	ASSERT_TRUE(!vs_idset_test_add(&set, 3), "id 3 is now a member");
}
