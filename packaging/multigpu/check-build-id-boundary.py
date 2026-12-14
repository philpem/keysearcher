#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Require source-revision compilation to remain in build_identity.cpp only.

The MultiGPU container build first caches all expensive provider objects with a
stable placeholder identity, then rebuilds the exact release identity. If the
revision compile definition leaks into a kernel or support source, every commit
would invalidate those objects and defeat that cache boundary.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any


class BoundaryError(RuntimeError):
    """The compile database does not preserve the build-identity boundary."""


def command_text(entry: dict[str, Any]) -> str:
    """Return one compile command from either standard database encoding."""
    command = entry.get("command")
    if isinstance(command, str):
        return command
    arguments = entry.get("arguments")
    if isinstance(arguments, list) and all(
        isinstance(argument, str) for argument in arguments
    ):
        return "\0".join(arguments)
    raise BoundaryError("compile database entry has no command or arguments")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("compile_database", type=pathlib.Path)
    parser.add_argument("build_id")
    parser.add_argument("identity_source")
    arguments = parser.parse_args()

    try:
        entries = json.loads(
            arguments.compile_database.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise BoundaryError(f"cannot read compile database: {error}") from error
    if not isinstance(entries, list):
        raise BoundaryError("compile database root is not an array")

    revision_sources: list[pathlib.Path] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise BoundaryError("compile database contains a non-object entry")
        if arguments.build_id not in command_text(entry):
            continue
        source = entry.get("file")
        if not isinstance(source, str):
            raise BoundaryError("revision-bearing compile entry omits its source")
        revision_sources.append(pathlib.Path(source))

    if not revision_sources:
        raise BoundaryError("no compile command contains the exact build identity")
    unexpected = sorted(
        str(source)
        for source in revision_sources
        if source.name != arguments.identity_source
    )
    if unexpected:
        raise BoundaryError(
            "build identity leaked into other translation units: "
            + ", ".join(unexpected)
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BoundaryError as error:
        print(f"build identity boundary check failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
