# Concurrent inserts that extend a PRISM index at the same time.
#
# An insert that fills the last page of a posting list allocates a new page at
# the end of the index. Inserts into different lists hold only their own
# list's lock, so several backends can extend the index at once. That has to
# go through the relation extension lock; without it two backends could be
# handed the same new block. Inserts then failed with "unexpected data beyond
# EOF in block N" or "buffer io ... is not owned by resource owner", or, with
# no error at all, one backend's entries were overwritten by the other's and
# committed rows were left out of the index.
#
# The race is timing-dependent, so this cannot pin it to a single
# interleaving. Instead it runs many concurrent bulk inserts through pgbench.
# The vectors are wide, so their codes fill posting pages quickly and the
# inserts extend the index often. It then requires every insert to succeed,
# every row to be in the index, and no page to belong to two posting chains.
# On the code before the fix, this failed in every run we tried.

use strict;
use warnings;

use PostgreSQL::Test::Cluster;
use PostgreSQL::Test::Utils;
use Test::More;

my $node = PostgreSQL::Test::Cluster->new('extend_race');
$node->init;
$node->start;

$node->safe_psql('postgres', 'CREATE EXTENSION pg_vectorsearch');

$node->safe_psql('postgres', q{
	CREATE TABLE race (id bigserial PRIMARY KEY, v vec16(1024));
	INSERT INTO race (v)
	SELECT (SELECT array_agg(random() - 0.5)
	        FROM generate_series(1, 1024) WHERE g > 0)::vec16(1024)
	FROM generate_series(1, 20000) g;
	CREATE INDEX race_ix ON race USING prism (v vec16_cosine_ops);
});

my $clients = 16;
my $tx      = 4;
my $rows    = 256;

# Each transaction inserts $rows new random vectors.
$node->pgbench(
	"--no-vacuum --client=$clients --jobs=$clients --transactions=$tx",
	0,
	[qr{processed: @{[ $clients * $tx ]}/@{[ $clients * $tx ]}}],
	[qr{^$}],
	'concurrent inserts that extend the index all succeed',
	{
		'001_extend_insert' => qq{
			INSERT INTO race (v)
			SELECT (SELECT array_agg(random() - 0.5)
			        FROM generate_series(1, 1024) WHERE g > 0)::vec16(1024)
			FROM generate_series(1, $rows) g;
		}
	});

my $expected = 20000 + $clients * $tx * $rows;
is($node->safe_psql('postgres', 'SELECT count(*) FROM race'),
	$expected, 'every inserted row committed');

# Every committed row has an entry on some posting page. prism_tids_clusters
# reports each cluster that holds a TID (a row the build replicated into two
# clusters is reported twice; a row the index lacks, not at all). It scans
# every block of the index rather than walking the posting chains, so it
# finds entries even on a page that a chain no longer reaches; the check
# below covers the chains themselves.
is( $node->safe_psql(
		'postgres', q{
		SELECT count(DISTINCT tid) FROM prism_tids_clusters(
			'race_ix', (SELECT array_agg(ctid) FROM race))}),
	$expected,
	'every committed row has an entry in the index');

# No page belongs to two posting chains. prism_posting_pages walks each chain
# from its head, so a block handed to two inserts at once shows up twice.
is( $node->safe_psql(
		'postgres', q{
		SELECT count(*) FROM (
			SELECT blkno FROM prism_posting_pages('race_ix')
			GROUP BY blkno HAVING count(*) > 1) shared}),
	'0',
	'no page is shared between posting chains');

$node->stop;
done_testing();
