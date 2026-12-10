# Copyright (c) 2026 Tiger Data, Inc.
# Licensed under the PostgreSQL License. See LICENSE for details.

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRUB = HERE.parent.parent / "scripts/ci/scrub-test-logs.py"

# A value with a newline, as a private key has.
VALUE = "first-line\nsecond-line"

TEXT_LOG = f"""Log of Meson test suite run on 2026-01-01T00:00:00

Inherited environment: HOME=/home/runner CANARY='{VALUE}' CI=true

==================================== 1/2 ====================================
test:         unit - first
result:       exit status 0
==============================================================================

==================================== 2/2 ====================================
test:         unit - second
result:       exit status 1
"""


class ScrubTestLogsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.logs = Path(temporary.name) / "meson-logs"
        self.logs.mkdir()

    def scrub(self, *directories):
        return subprocess.run(
            [sys.executable, str(SCRUB), *map(str, directories)],
            capture_output=True,
            text=True,
        )

    def test_text_log_loses_the_environment(self):
        log = self.logs / "testlog.txt"
        log.write_text(TEXT_LOG)
        self.assertEqual(0, self.scrub(self.logs).returncode)
        scrubbed = log.read_text()
        self.assertNotIn("first-line", scrubbed)
        self.assertNotIn("second-line", scrubbed)
        self.assertNotIn("HOME=", scrubbed)
        self.assertIn("1/2", scrubbed)
        self.assertIn("unit - first", scrubbed)
        self.assertIn("unit - second", scrubbed)
        self.assertIn("exit status 1", scrubbed)

    def test_environment_without_a_test_is_removed_to_the_end(self):
        log = self.logs / "testlog.txt"
        log.write_text(f"Inherited environment: CANARY='{VALUE}'\n")
        self.assertEqual(0, self.scrub(self.logs).returncode)
        self.assertNotIn("second-line", log.read_text())

    def test_json_log_loses_env_and_keeps_the_rest(self):
        log = self.logs / "testlog.json"
        records = [
            {"name": "first", "result": "OK", "env": {"CANARY": VALUE}},
            {"name": "second", "result": "FAIL", "env": {"CANARY": VALUE}},
        ]
        log.write_text("".join(json.dumps(r) + "\n" for r in records))
        self.assertEqual(0, self.scrub(self.logs).returncode)
        scrubbed = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(
            [
                {"name": "first", "result": "OK"},
                {"name": "second", "result": "FAIL"},
            ],
            scrubbed,
        )

    def test_unparseable_json_line_is_dropped(self):
        log = self.logs / "testlog.json"
        log.write_text('{"name": "first", "env": {"CANARY": "first-line"\n')
        self.assertEqual(0, self.scrub(self.logs).returncode)
        self.assertEqual("", log.read_text())

    def test_other_files_are_untouched(self):
        other = self.logs / "meson-log.txt"
        other.write_text("Inherited environment: kept\n")
        self.assertEqual(0, self.scrub(self.logs).returncode)
        self.assertEqual("Inherited environment: kept\n", other.read_text())

    def test_missing_directory_is_skipped(self):
        missing = self.logs / "absent"
        self.assertEqual(0, self.scrub(missing, self.logs).returncode)


if __name__ == "__main__":
    unittest.main()
