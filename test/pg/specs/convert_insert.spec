# Converting a list to fastscan, against an insert into the same list.
#
# prism_convert_posting_to_fastscan copies a list's entries into a new chain
# and then repoints the centroid leaf at it. An insert that lands in the old
# chain after the copy is not in the new chain, so once the leaf moves no scan
# can find that row. Conversion therefore holds the list's page lock -- the
# lock inserts append under -- from the copy until the old chain is retired,
# as a split does, and moves the leaf and retires the old head in one WAL
# record. An insert routed to the old head waits for that lock and then finds
# the head retired and routes again, to the new chain.
#
# Injection points pause the conversion after the copy, with the leaf not yet
# moved (prism-convert-locked), and stand in for an error after the leaf has
# moved (prism-convert-published).
#
# Requires a PostgreSQL built with injection points (same gate as
# insert_serialize).
#
# Fixture: one AoS list of 60 points along the x-axis. The probe row sits at
# [61,0,0], beyond every existing point, so it is the single nearest row to
# itself.

setup
{
    CREATE EXTENSION injection_points;
    CREATE TABLE conv (id int, v vec32(3));
    INSERT INTO conv SELECT g, format('[%s,0,0]', g)::vec32
        FROM generate_series(1, 60) g;
    CREATE INDEX conv_idx ON conv USING prism (v)
        WITH (nlist = 1, fastscan = off, centroid_fastscan = off);
}

teardown
{
    DROP TABLE conv;
    SELECT injection_points_detach('prism-convert-locked');
    SELECT injection_points_detach('prism-convert-published');
    DROP EXTENSION injection_points;
}

# The paused conversion. set_local confines the injection points to this
# session; notices are suppressed because they name block numbers.
session c
setup
{
    SET client_min_messages = warning;
    SELECT injection_points_set_local();
    SELECT injection_points_attach('prism-convert-locked', 'wait');
    SELECT injection_points_attach('prism-convert-published', 'notice');
}
step c_fail
{
    SELECT injection_points_detach('prism-convert-published');
    SELECT injection_points_attach('prism-convert-published', 'error');
}
step c_convert { CALL prism_convert_posting_to_fastscan('conv_idx', 0); }

# The insert. It routes to the old head while the leaf still points there.
session i
step i_ins { INSERT INTO conv VALUES (1001, '[61,0,0]'); }

session obs
setup { SET enable_seqscan = off; SET prism.nprobe = 1; }
step o_wake { SELECT injection_points_wakeup('prism-convert-locked'); }
step o_probe
{
    SELECT count(*) AS found FROM (
        SELECT id FROM conv ORDER BY v <-> '[61,0,0]' LIMIT 1) t
        WHERE id = 1001;
}
step o_rows
{
    SELECT count(*) AS indexed FROM (
        SELECT id FROM conv ORDER BY v <-> '[1,0,0]' LIMIT 1000) t;
}
step o_converted
{
    SELECT bool_or(format = 'fastscan') AS converted
        FROM prism_posting_pages('conv_idx');
}

# The conversion pauses holding the head's page lock; the insert routes to the
# old head and blocks (<waiting ...>); wake lets the conversion move the leaf
# and retire the old head; the insert then routes again into the new chain.
# The row must be found, and every one of the 61 rows must be reachable.
permutation c_convert i_ins o_wake o_probe o_rows o_converted

# The same, but the conversion fails after it has moved the leaf, while the
# insert is still waiting. The failed transaction releases the page lock; the
# old head was retired in the same WAL record as the move, so the insert still
# routes to the new chain rather than the old one.
permutation c_fail c_convert i_ins o_wake o_probe o_rows o_converted

# The insert commits before the conversion starts: the copy carries it over.
permutation i_ins c_convert o_wake o_probe o_rows o_converted

# Control: the same insert with no conversion running.
permutation i_ins o_probe o_rows
