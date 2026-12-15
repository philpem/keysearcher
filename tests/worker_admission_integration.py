#!/usr/bin/env python3
"""Verify fatal CPU admission wakes another executor and exits promptly.

The unavailable FPGA would otherwise consume two five-second reconstruction
delays before escalating. A deliberately impossible required-CPU threshold
must instead request process-wide abandonment as soon as its benchmark ends.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile


def main() -> int:
    if len(sys.argv) != 2:
        raise RuntimeError("expected the worker executable path")

    executable = pathlib.Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as temporary_directory:
        state_directory = pathlib.Path(temporary_directory) / "state"
        state_directory.mkdir(mode=0o700)
        command = [
            str(executable),
            "--server",
            "http://127.0.0.1:1",
            "--state-dir",
            str(state_directory),
            "--no-gpus",
            "--fpga",
            "unavailable=uart:/keysearcher-test-missing-uart",
            "--cpu-threads",
            "1",
            "--cpu-min-rate",
            "18446744073709551615",
        ]
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=8,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                "fatal CPU admission left the FPGA executor running"
            ) from error

    if result.returncode == 0:
        raise RuntimeError("fatal CPU admission returned success")
    if "below the aggregate minimum" not in result.stderr:
        raise RuntimeError(
            "worker did not report the required CPU admission failure\n" +
            result.stderr
        )
    if "Shutdown complete." not in result.stderr:
        raise RuntimeError(
            "worker did not complete process-wide admission shutdown\n" +
            result.stderr
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
