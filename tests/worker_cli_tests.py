#!/usr/bin/env python3
"""Verify that invalid worker options identify the exact operator error."""

from __future__ import annotations

import subprocess
import sys


def expect_rejected(executable: str, arguments: list[str], expected: str) -> None:
    result = subprocess.run(
        [executable, *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode == 0:
        raise RuntimeError(f"worker unexpectedly accepted: {' '.join(arguments)}")
    if expected not in result.stderr:
        raise RuntimeError(
            f"worker did not explain {' '.join(arguments)}\n"
            f"expected: {expected}\n"
            f"stderr: {result.stderr}"
        )


def main() -> int:
    if len(sys.argv) != 2:
        raise RuntimeError("expected the keysearcher_worker executable path")
    executable = sys.argv[1]
    expect_rejected(executable, ["--server"], "--server requires a value")
    expect_rejected(
        executable,
        ["--state", "first.db", "--state-dir", "second", "--list-devices"],
        "--state and --state-dir cannot be combined",
    )
    expect_rejected(
        executable,
        ["--backend", "cpu", "--gpus", "auto", "--list-devices"],
        "--backend cannot be combined with --gpus, --gpu or --require-gpu",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
