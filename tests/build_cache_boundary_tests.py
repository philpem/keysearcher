# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the provider build-cache identity boundary.

The expensive HIP and SYCL objects are cached independently of the source
revision attached to a package. These tests require the boundary checker to
accept the one intended identity source and reject a revision definition that
leaks into another translation unit.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest


CHECKER = (
    pathlib.Path(__file__).parents[1]
    / "packaging"
    / "multigpu"
    / "check-build-id-boundary.py"
)
BUILD_ID = "1" * 40


def compile_entry(source: str, include_build_id: bool) -> dict[str, str]:
    """Construct the relevant subset of one compilation database entry."""
    definition = (
        f" -DKEYSEARCHER_PROVIDER_BUILD={BUILD_ID}" if include_build_id else ""
    )
    return {
        "directory": "/build",
        "command": f"c++{definition} -c {source}",
        "file": source,
    }


def run_checker(entries: list[dict[str, str]]) -> subprocess.CompletedProcess[str]:
    """Run the real command-line checker against a temporary database."""
    with tempfile.TemporaryDirectory() as temporary:
        database = pathlib.Path(temporary) / "compile_commands.json"
        database.write_text(json.dumps(entries), encoding="utf-8")
        return subprocess.run(
            [
                sys.executable,
                str(CHECKER),
                str(database),
                BUILD_ID,
                "build_identity.cpp",
            ],
            check=False,
            capture_output=True,
            text=True,
        )


class BuildCacheBoundaryTests(unittest.TestCase):
    def test_accepts_identity_source_only(self) -> None:
        result = run_checker(
            [
                compile_entry("/source/build_identity.cpp", True),
                compile_entry("/source/kernel.cpp", False),
            ]
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_rejects_revision_definition_in_provider_source(self) -> None:
        result = run_checker(
            [
                compile_entry("/source/build_identity.cpp", True),
                compile_entry("/source/provider.cpp", True),
            ]
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("provider.cpp", result.stderr)

    def test_rejects_missing_identity_definition(self) -> None:
        result = run_checker([compile_entry("/source/kernel.cpp", False)])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no compile command", result.stderr)


if __name__ == "__main__":
    unittest.main()
