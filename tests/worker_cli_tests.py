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
        "[Host CPU] Checking backend with 1 thread at idle priority...",
        "[Host CPU] Startup diagnostics passed: found the known key",
        "correctly rejected the absent key",
    )
    for expected in expected_output:
        if expected not in result.stderr:
            raise RuntimeError(
                f"worker startup output did not contain {expected!r}\n"
                f"stderr: {result.stderr}"
            )
    if "PASS\tstable_id=" in result.stderr:
        raise RuntimeError(
            "worker still emitted the machine-oriented PASS record in human mode"
        )


def expect_information_options(executable: str, expected_version: str) -> None:
    help_result = run_worker(executable, ["--help"])
    if help_result.returncode != 0 or help_result.stderr:
        raise RuntimeError(
            "--help did not exit cleanly on standard output\n"
            f"stdout: {help_result.stdout}\nstderr: {help_result.stderr}"
        )
    for expected in (
        "Usage: keysearcher_worker",
        "--no-cpu",
        "--cpu-priority",
        "--gpu-duty-cycle",
        "--gpu-performance-log",
        "--gpu-benchmark",
        "--max-run-time",
        "--self-test",
    ):
        if expected not in help_result.stdout:
            raise RuntimeError(f"--help omitted {expected!r}")

    version_result = run_worker(executable, ["--version"])
    expected_output = f"Keysearcher {expected_version}\n"
    if (
        version_result.returncode != 0
        or version_result.stdout != expected_output
        or version_result.stderr
    ):
        raise RuntimeError(
            "--version output is incorrect\n"
            f"stdout: {version_result.stdout}\nstderr: {version_result.stderr}"
        )

    devices_result = run_worker(executable, ["--no-gpus", "--list-devices"])
    if devices_result.returncode != 0 or not devices_result.stdout.startswith(
        "ID\tPROVIDER\tDEVICE\ncpu\tcpu\tHost CPU\n"
    ):
        raise RuntimeError(
            "--list-devices did not emit a labelled table\n"
            f"stdout: {devices_result.stdout}\nstderr: {devices_result.stderr}"
        )


def main() -> int:
    if len(sys.argv) != 3:
        raise RuntimeError(
            "expected the keysearcher_worker executable path and version"
        )
    executable = sys.argv[1]
    expected_version = sys.argv[2]
    expect_information_options(executable, expected_version)
    expect_startup_reporting(executable, expected_version)
    expect_rejected(executable, ["--server"], "--server requires a value")
    expect_rejected(
        executable,
        ["--max-run-time", "0"],
        "--max-run-time must be a positive integer number of seconds",
    )
    expect_rejected(
        executable,
        ["--max-run-time", "1", "--register-only"],
        "--max-run-time is valid only when processing campaign work",
    )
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
    expect_rejected(
        executable,
        ["--gpu-duty-cycle", "4", "--list-devices"],
        "--gpu-duty-cycle must be an integer between 5 and 100",
    )
    expect_rejected(
        executable,
        ["--gpu-duty-cycle", "50", "--no-gpus", "--list-devices"],
        "--no-gpus cannot be combined with GPU selection options",
    )
    expect_rejected(
        executable,
        ["--cpu-threads", "0", "--list-devices"],
        "use --no-cpu to disable CPU execution",
    )
    expect_rejected(
        executable,
        ["--no-cpu", "--cpu-threads", "1", "--self-test"],
        "CPU configuration options cannot be combined with --no-cpu",
    )
    expect_rejected(
        executable,
        ["--backend", "cpu", "--no-cpu", "--self-test"],
        "--backend includes cpu but --no-cpu disables CPU execution",
    )
    expect_rejected(
        executable,
        ["--no-cpu", "--no-gpus", "--self-test"],
        "executor selection produced no usable devices",
    )
    expect_rejected(
        executable,
        ["--gpu-performance-log", "result.log", "--no-gpus"],
        "--gpu-performance-log cannot be combined with --no-gpus",
    )
    expect_rejected(
        executable,
        ["--gpu-benchmark", "result.log", "--no-gpus"],
        "--gpu-benchmark cannot be combined with --no-gpus",
    )
    expect_rejected(
        executable,
        [
            "--gpu-performance-log",
            "qualified.log",
            "--gpu-benchmark",
            "quick.log",
        ],
        "--gpu-performance-log and --gpu-benchmark cannot be combined",
    )
    expect_rejected(
        executable,
        ["--hip-performance-log", "result.log", "--no-gpus"],
        "--gpu-performance-log cannot be combined with --no-gpus",
    )
    expect_rejected(
        executable,
        [
            "--gpu-performance-log",
            "first.log",
            "--hip-performance-log",
            "second.log",
        ],
        "GPU performance log option was specified more than once",
    )
    expect_rejected(
        executable,
        [
            "--gpu-performance-log",
            "result.log",
            "--gpu-duty-cycle",
            "50",
        ],
        "--gpu-performance-log requires a 100% GPU duty cycle",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
