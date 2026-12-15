#!/usr/bin/env python3
"""Verify worker command-line diagnostics and human startup reporting."""

from __future__ import annotations

import subprocess
import sys


def run_worker(
    executable: str, arguments: list[str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [executable, *arguments],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )


def expect_rejected(executable: str, arguments: list[str], expected: str) -> None:
    result = run_worker(executable, arguments)
    if result.returncode == 0:
        raise RuntimeError(f"worker unexpectedly accepted: {' '.join(arguments)}")
    if expected not in result.stderr:
        raise RuntimeError(
            f"worker did not explain {' '.join(arguments)}\n"
            f"expected: {expected}\n"
            f"stderr: {result.stderr}"
        )


def expect_startup_reporting(executable: str, expected_version: str) -> None:
    result = run_worker(
        executable,
        [
            "--backend",
            "cpu",
            "--no-gpus",
            "--cpu-threads",
            "1",
            "--cpu-priority",
            "idle",
            "--self-test",
        ],
    )
    if result.returncode != 0:
        raise RuntimeError(
            "worker startup self-test failed\n"
            f"stdout: {result.stdout}\n"
            f"stderr: {result.stderr}"
        )

    expected_banner = (
        f"Keysearcher {expected_version}"
        " -- <https://github.com/philpem/keysearcher>"
        " -- <https://keysearcher.philpem.me.uk>\n"
        "(C) 2026 Phil Pemberton <philpem@philpem.me.uk>. GPLv3."
    )
    if expected_banner not in result.stderr:
        raise RuntimeError(
            f"worker did not report version banner {expected_banner!r}\n"
            f"stderr: {result.stderr}"
        )

    expected_output = (
        "Checking Host CPU backend with 1 thread at idle priority...",
        "Host CPU passed startup diagnostics: found the known key",
        "correctly rejected the absent key",
    )
    for expected in expected_output:
        if expected not in result.stdout:
            raise RuntimeError(
                f"worker startup output did not contain {expected!r}\n"
                f"stdout: {result.stdout}"
            )
    if "PASS\tstable_id=" in result.stdout:
        raise RuntimeError(
            "worker still emitted the machine-oriented PASS record in human mode"
        )


def main() -> int:
    if len(sys.argv) != 3:
        raise RuntimeError(
            "expected the keysearcher_worker executable path and version"
        )
    executable = sys.argv[1]
    expected_version = sys.argv[2]
    expect_startup_reporting(executable, expected_version)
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
