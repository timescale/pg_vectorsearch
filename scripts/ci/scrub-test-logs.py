#!/usr/bin/env python3
# Copyright (c) 2026 Tiger Data, Inc.
# Licensed under the PostgreSQL License. See LICENSE for details.

"""Remove the environment from meson's test logs.

meson records the environment of the test run in testlog*.txt and in
every record of testlog*.json. A runner's environment can hold
credentials, and CI uploads these logs as artifacts.

Usage: scrub-test-logs.py <meson-logs dir>...

A directory that does not exist is skipped, so the script can run after
a build that failed before any test.
"""

import json
import os
import re
import sys
from pathlib import Path

ENV_START = "Inherited environment:"
TEST_HEADER = re.compile(r"^=+ \d+/\d+ =+$")


def replace(path, text):
    """Write through a temporary file so no partial log is left behind."""
    temporary = path.with_name(path.name + ".scrub")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def scrub_text(path):
    """Drop the environment block, which ends at the first test header.

    A value can span lines, so the block is not a single line.
    """
    kept = []
    in_env = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines(
        keepends=True
    ):
        if line.startswith(ENV_START):
            in_env = True
            kept.append(ENV_START + " (removed)\n\n")
        elif in_env and TEST_HEADER.match(line.rstrip("\n")):
            in_env = False
        if not in_env:
            kept.append(line)
    replace(path, "".join(kept))


def scrub_json(path):
    """Drop the env member of each record. A line that fails to parse is
    dropped, since it cannot be shown to be free of the environment."""
    kept = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            record.pop("env", None)
        kept.append(json.dumps(record) + "\n")
    replace(path, "".join(kept))


def main(argv):
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    for directory in map(Path, argv[1:]):
        for path in sorted(directory.glob("testlog*.txt")):
            scrub_text(path)
            print(f"scrubbed {path}")
        for path in sorted(directory.glob("testlog*.json")):
            scrub_json(path)
            print(f"scrubbed {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
