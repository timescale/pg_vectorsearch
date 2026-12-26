# PostgreSQL regression tests using pg_regress

fs_tap = import('fs')

if not build_pg_extension
  message('Skipping regression tests (PostgreSQL headers not available)')
else
  pg_regress = find_program(
    pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'regress' / 'pg_regress',
    'pg_regress',
    required: false,
  )

  if pg_regress.found()
    # Generate postgresql.conf snippet for temp instance. logging_collector is
    # on so build_logging.sql can read the server log via pg_current_logfile()
    # (it asserts the build-introspection log output); harmless for the other
    # tests, which do not read the log.
    # The log is not rotated by age, since the test reads one file by name and
    # a run that crosses midnight would otherwise move on to a new one.
    pg_test_conf = configure_file(
      output: 'pgvs_test.conf',
      command: ['sh', '-c',
        'printf "search_path = \'public\'\\n' +
        'logging_collector = on\\n' +
        'log_rotation_age = 0\\n" > @OUTPUT@'],
    )

    # scripts/ci/upgrade-test.sh reads this list to run the same tests
    # against an updated extension, so keep it one name per line.
    test_names = [
      'vec32',
      'vec16',
      'distance',
      'operators',
      'rabitq',
      'prism',
      'mutations',
      'rerank',
      'inspect',
      'parallel',
      'build_logging',
      'cost',
      'query_settings',
      'tie_break',
      'scan_stats',
      'empty_table',
      'zero_vec32s',
      'row_estimate',
      'index_stats',
      'split',
      'posting_reference_float32',
    ]

    # Test-only SQL entry points (extra introspection the extension
    # itself must not ship). Always built; a test CREATEs its functions
    # against this library explicitly. Installed next to the extension
    # so tests can reference it as $libdir/pgvs_test_helpers.
    pgvs_test_helpers_so = shared_module('pgvs_test_helpers',
      'src/test_helpers.c',
      c_args: pg_ext_cflags,
      link_args: pg_ldflags,
      include_directories: src_inc,
      name_prefix: '',
      install: true,
      install_dir: pg_pkglibdir,
      install_mode: 'rw-r--r--',
      override_options: ['b_lundef=false', 'warning_level=1', 'werror=false'],
    )

    test('regress',
      pg_regress,
      args: [
        '--inputdir=' + meson.current_source_dir(),
        '--outputdir=' + meson.current_build_dir(),
        '--bindir=' + pg_bindir,
        '--temp-instance=' + meson.project_build_root() / 'testdb',
        '--temp-config=' + meson.current_build_dir() / 'pgvs_test.conf',
        '--load-extension=pg_vectorsearch',
      ] + test_names,
      depends: [pgvs_ext_so, pgvs_test_helpers_so],
      timeout: 300,
      is_parallel: false,
      protocol: 'tap',
    )

    # Extension install-time schema behavior: this manages its own
    # CREATE/DROP EXTENSION cycles (including a SCHEMA clause and an
    # expected-to-fail ALTER EXTENSION), which would pull the extension out
    # from under every other script in the shared schedule above -- hence
    # its own temp instance and no --load-extension.
    test('regress_extension',
      pg_regress,
      args: [
        '--inputdir=' + meson.current_source_dir(),
        '--outputdir=' + meson.current_build_dir(),
        '--bindir=' + pg_bindir,
        '--temp-instance=' + meson.project_build_root() / 'extension_testdb',
        'extension',
      ],
      depends: [pgvs_ext_so],
      timeout: 60,
      is_parallel: false,
      protocol: 'tap',
    )

    # Isolation tests for incremental writes (MVCC visibility + rebuild vs an
    # open insert). Unlike the build-progress spec below, these need no
    # injection points.
    pg_isolation_regress_mut = find_program(
      pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'isolation' / 'pg_isolation_regress',
      'pg_isolation_regress',
      required: false,
    )
    if pg_isolation_regress_mut.found()
      test('isolation_mutations',
        pg_isolation_regress_mut,
        args: [
          '--inputdir=' + meson.current_source_dir(),
          '--outputdir=' + meson.current_build_dir(),
          '--bindir=' + pg_bindir,
          '--temp-instance=' + meson.project_build_root() / 'mut_isolation_testdb',
          '--temp-config=' + meson.current_build_dir() / 'pgvs_test.conf',
          '--load-extension=pg_vectorsearch',
          'mutations_concurrent',
          'build_serialize',
          'maintenance_privilege',
          'cache_invalidation',
        ],
        depends: [pgvs_ext_so],
        timeout: 120,
        is_parallel: false,
        protocol: 'tap',
      )
    endif
  else
    message('pg_regress not found, skipping PostgreSQL regression tests')
  endif

  # ------------------------------------------------------------------
  # TAP tests
  #
  # Scenarios that need more than one cluster -- streaming replication --
  # so pg_regress cannot express them. They use PostgreSQL's own
  # PostgreSQL::Test::Cluster, which ships in the pgxs tree, and are
  # skipped (not failed) when perl or those modules are absent.
  # ------------------------------------------------------------------
  tap_opt = get_option('tap_tests')
  perl = find_program('perl', required: false)
  pg_perl_dir = pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'perl'

  # Load the module rather than just checking the directory: PostgreSQL::Test
  # pulls in IPC::Run, which the pgxs tree does not ship and which is missing
  # on plenty of otherwise-ready machines. Checking for the directory alone
  # would turn that into a test failure instead of a skip.
  tap_ready = false
  if perl.found() and fs_tap.is_dir(pg_perl_dir)
    # PostgreSQL::Test::Utils opens a log file named after $0 as soon as it is
    # loaded, so probing for the module drops a "regress_log_-e" in whatever
    # directory this runs from -- the source tree. Point its log and scratch
    # directories at the build tree instead.
    tap_probe = run_command(
      perl, '-I', pg_perl_dir, '-MPostgreSQL::Test::Cluster', '-e', '1',
      env: {
        'TESTLOGDIR': meson.current_build_dir() / 'tap_probe_log',
        'TESTDIR': meson.current_build_dir(),
      },
      check: false,
    )
    tap_ready = tap_probe.returncode() == 0
    if not tap_ready
      message('PostgreSQL::Test not loadable: ' + tap_probe.stderr().strip())
    endif
  endif

  if tap_opt.enabled() and not tap_ready
    error('tap_tests=enabled but perl + PostgreSQL::Test + IPC::Run are not '
          + 'available (install libipc-run-perl, or use -Dtap_tests=auto)')
  endif

  if tap_ready and not tap_opt.disabled()
    test('tap_replication',
      find_program(meson.current_source_dir() / 't' / 'run-tap.sh'),
      args: [
        meson.current_source_dir() / 't' / '001_replication.pl',
      ],
      env: {
        'PG_PERL_DIR': pg_perl_dir,
        'PATH': pg_bindir + ':' + run_command(
          'sh', '-c', 'echo $PATH', check: true).stdout().strip(),
        'PG_REGRESS': pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'regress'
                      / 'pg_regress',
        'TESTDATADIR': meson.current_build_dir() / 'tmp_check',
        'TESTLOGDIR': meson.current_build_dir() / 'tap_log',
      },
      depends: [pgvs_ext_so],
      timeout: 300,
      is_parallel: false,
      protocol: 'tap',
    )
  else
    message('skipping TAP tests (perl / PostgreSQL::Test unavailable, or '
            + 'tap_tests=disabled)')
  endif

  # ------------------------------------------------------------------
  # Injection-point isolation tests
  #
  # These pause an in-progress index build via an injection point so a
  # second session can observe locking / progress state. They are skipped
  # (not failed) unless both hold:
  #   1. PostgreSQL was built with injection points (USE_INJECTION_POINTS).
  #   2. The injection_points test extension is installed in the prefix.
  #      PostgreSQL's meson build does not install test modules, so install
  #      it against the target PG with, e.g.:
  #        make -C <pg-srcdir>/src/test/modules/injection_points \
  #             install USE_PGXS=1 PG_CONFIG=<prefix>/bin/pg_config
  # ------------------------------------------------------------------
  fs = import('fs')
  have_injection_points = cc.has_header_symbol(
    'pg_config.h',
    'USE_INJECTION_POINTS',
    args: ['-I' + pg_includedir_server] + pg_cflags,
  )
  injection_points_installed = fs.is_file(
    pg_sharedir / 'extension' / 'injection_points.control')

  if not have_injection_points
    message(
      'Skipping isolation tests (PostgreSQL not built with injection points)')
  elif not injection_points_installed
    message(
      'Skipping isolation tests (injection_points extension not installed; ' +
      'build it against this PostgreSQL with make ... install USE_PGXS=1)')
  else
    pg_isolation_regress = find_program(
      pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'isolation' / 'pg_isolation_regress',
      'pg_isolation_regress',
      required: false,
    )

    if not pg_isolation_regress.found()
      message('pg_isolation_regress not found, skipping isolation tests')
    else
      # The injection_points extension is installed in the standard location,
      # so the temp instance only needs the search_path (same as regress).
      iso_conf = configure_file(
        output: 'pgvs_isolation.conf',
        command: ['sh', '-c',
          'echo "search_path = \'public\'" > @OUTPUT@'],
      )

      # PostgreSQL 18 and older read the phase number handed to
      # ambuildphasename as a by-value int32, which on a 32-bit server is
      # the address of the int8 argument instead. pg_stat_progress_create_index
      # then shows every phase of every access method as plain "building
      # index", so the specs that read our phase names cannot pass there.
      isolation_specs = []
      if cc.sizeof('void *') > 4 or pg_version_num >= 19
        isolation_specs += ['build_progress', 'build_progress_phases']
      endif
      isolation_specs += [
        'build_cancel',
        'refine_gate',
        'scan_progress',
        'insert_serialize',
        'split_race',
        'split_toast_lock',
        'maintenance_lock',
        'split_insert_retry',
      ]

      test('isolation',
        pg_isolation_regress,
        args: [
          '--inputdir=' + meson.current_source_dir(),
          '--outputdir=' + meson.current_build_dir(),
          '--bindir=' + pg_bindir,
          '--temp-instance=' + meson.project_build_root() / 'isolation_testdb',
          '--temp-config=' + meson.current_build_dir() / 'pgvs_isolation.conf',
          '--load-extension=pg_vectorsearch',
        ] + isolation_specs,
        depends: [pgvs_ext_so],
        timeout: 120,
        is_parallel: false,
        protocol: 'tap',
      )
    endif

    # Crash recovery mid-split. Needs injection points to enter the window
    # deterministically and PostgreSQL::Test to stop the cluster hard, so it
    # is gated on both.
    if tap_ready and not tap_opt.disabled()
      test('tap_split_crash',
        find_program(meson.current_source_dir() / 't' / 'run-tap.sh'),
        args: [
          meson.current_source_dir() / 't' / '002_split_crash.pl',
        ],
        env: {
          'PG_PERL_DIR': pg_perl_dir,
          'PATH': pg_bindir + ':' + run_command(
            'sh', '-c', 'echo $PATH', check: true).stdout().strip(),
          'PG_REGRESS': pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'regress'
                        / 'pg_regress',
          'TESTDATADIR': meson.current_build_dir() / 'tmp_check_crash',
          'TESTLOGDIR': meson.current_build_dir() / 'tap_log_crash',
        },
        depends: [pgvs_ext_so],
        timeout: 300,
        is_parallel: false,
        protocol: 'tap',
      )

      # A known race between a split and a rolled-back insert, reproduced
      # inside a TODO block, so it reports as an expected failure and turns
      # into an unexpected pass if the race is ever fixed.
      test('tap_split_toast_race',
        find_program(meson.current_source_dir() / 't' / 'run-tap.sh'),
        args: [
          meson.current_source_dir() / 't' / '003_split_toast_race.pl',
        ],
        env: {
          'PG_PERL_DIR': pg_perl_dir,
          'PATH': pg_bindir + ':' + run_command(
            'sh', '-c', 'echo $PATH', check: true).stdout().strip(),
          'PG_REGRESS': pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'regress'
                        / 'pg_regress',
          'TESTDATADIR': meson.current_build_dir() / 'tmp_check_toast_race',
          'TESTLOGDIR': meson.current_build_dir() / 'tap_log_toast_race',
        },
        depends: [pgvs_ext_so],
        timeout: 300,
        is_parallel: false,
        protocol: 'tap',
      )

      # An insert that errors between editing a page and committing it leaves
      # nothing behind; checked on a standby with wal_consistency_checking.
      test('tap_write_error',
        find_program(meson.current_source_dir() / 't' / 'run-tap.sh'),
        args: [
          meson.current_source_dir() / 't' / '005_write_error.pl',
        ],
        env: {
          'PG_PERL_DIR': pg_perl_dir,
          'PATH': pg_bindir + ':' + run_command(
            'sh', '-c', 'echo $PATH', check: true).stdout().strip(),
          'PG_REGRESS': pg_pkglibdir / 'pgxs' / 'src' / 'test' / 'regress'
                        / 'pg_regress',
          'TESTDATADIR': meson.current_build_dir() / 'tmp_check_write_error',
          'TESTLOGDIR': meson.current_build_dir() / 'tap_log_write_error',
        },
        depends: [pgvs_ext_so],
        timeout: 300,
        is_parallel: false,
        protocol: 'tap',
      )
    endif
  endif
endif
