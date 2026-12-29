# An insert that ERRORs after editing an index page, before committing it, must
# leave nothing behind: the next write's WAL record is computed against the
# page as the server holds it, so unlogged edits left in a shared buffer would
# make that page differ on a standby until something rewrote it whole.
#
# The insert is stopped with an injection point between the edit and the
# commit. The primary's index pages must then be byte for byte as before the
# insert. The same row is then inserted again for real; the primary runs with
# wal_consistency_checking = 'generic', so a streaming standby checks each
# replayed record's page against the image the record carries, and the test
# also compares every page's bytes (except LSN and checksum) at the end.
# Run twice: on pages last written by the build (they still have a hole between
# pd_lower and pd_upper) and on pages already rewritten at runtime.

use strict;
use warnings FATAL => 'all';

use PostgreSQL::Test::Cluster;
use PostgreSQL::Test::Utils;
use Test::More;

my $primary = PostgreSQL::Test::Cluster->new('primary');
$primary->init(allows_streaming => 1);
$primary->append_conf('postgresql.conf', "wal_consistency_checking = 'generic'");
$primary->start;

if ($primary->psql('postgres', 'CREATE EXTENSION injection_points') != 0)
{
	plan skip_all => 'injection_points extension not available';
}
if ($primary->psql('postgres', 'CREATE EXTENSION pageinspect') != 0)
{
	plan skip_all => 'pageinspect not available';
}
$primary->safe_psql('postgres', 'CREATE EXTENSION pg_vectorsearch');

$primary->backup('base');
my $standby = PostgreSQL::Test::Cluster->new('standby');
$standby->init_from_backup($primary, 'base', has_streaming => 1);
$standby->start;

my $dim = 8;
sub vec_sql
{
	my ($id) = @_;
	return "('[' || (SELECT string_agg((sin($id * 0.37 + j))::text, ',') "
	  . "FROM generate_series(1, $dim) j) || ']')::vec32($dim)";
}

# One list, AoS pages, so every insert appends to the same chain.
$primary->safe_psql('postgres', <<"SQL");
CREATE TABLE ev (id int PRIMARY KEY, v vec32($dim));
INSERT INTO ev SELECT g, @{[ vec_sql('g') ]} FROM generate_series(1, 40) g;
CREATE INDEX ev_ix ON ev USING prism (v) WITH (nlist = 1, fastscan = off, centroid_fastscan = off);
SQL

my $pages = <<'SQL';
SELECT b || ':' || md5(substr(get_raw_page('ev_ix', b), 11))
FROM generate_series(0, pg_relation_size('ev_ix') / current_setting('block_size')::int - 1) b
ORDER BY b
SQL

sub failed_then_good_insert
{
	my ($id, $label) = @_;
	my $before = $primary->safe_psql('postgres', $pages);
	$primary->safe_psql('postgres',
		"SELECT injection_points_attach('prism-insert-edited', 'error')");
	my ($rc, $out, $err) = $primary->psql('postgres',
		"INSERT INTO ev VALUES ($id, @{[ vec_sql($id) ]})");
	isnt($rc, 0, "$label: insert fails at the injection point");
	like($err, qr/prism-insert-edited/, "$label: failure comes from the injection point");
	$primary->safe_psql('postgres',
		"SELECT injection_points_detach('prism-insert-edited')");
	is($primary->safe_psql('postgres', $pages), $before,
		"$label: the failed insert left every index page as it was");

	# The retry and one more insert both write the same page as deltas.
	$primary->safe_psql('postgres',
		"INSERT INTO ev VALUES ($id, @{[ vec_sql($id) ]}), "
		. "($id + 1, @{[ vec_sql($id + 1) ]})");

	# A replay mismatch stops the standby; fail here rather than at the timeout.
	ok(eval { $primary->wait_for_catchup($standby); 1 },
		"$label: standby replays the WAL")
	  or BAIL_OUT("$label: standby stopped replaying: "
		  . ($standby->log_contains('inconsistent page found')
			? 'inconsistent page found' : $@));
	my @p = split /\n/, $primary->safe_psql('postgres', $pages);
	my @s = split /\n/, $standby->safe_psql('postgres', $pages);
	is_deeply(\@s, \@p, "$label: every index page matches on the standby");

	my $query = "SELECT id FROM ev ORDER BY v <-> @{[ vec_sql($id) ]} LIMIT 1000";
	like($primary->safe_psql('postgres',
			"SET enable_seqscan = off; EXPLAIN (COSTS OFF) $query"),
		qr/ev_ix/, "$label: the search uses the index");
	my $found = $primary->safe_psql('postgres', <<"SQL");
SET enable_seqscan = off;
SET prism.nprobe = 1;
SELECT count(*) FROM ($query) s
 WHERE id IN (1, $id, $id + 1);
SQL
	is($found, '3', "$label: old and new rows are found through the index");
}

# Pages last written by the build: the first runtime write covers the hole.
failed_then_good_insert(101, 'after build');

# Pages already rewritten at runtime.
failed_then_good_insert(201, 'after runtime writes');

# The standby's consistency checks would have stopped replay on a mismatch.
ok($standby->log_contains('inconsistent page found') == 0,
	'standby found no inconsistent page during replay');

$standby->stop;
$primary->stop;
done_testing();
