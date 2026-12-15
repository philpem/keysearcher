#!/usr/bin/env python3
"""Exercise two-stage shutdown against a small in-process worker API.

The assignment is deliberately long enough to interrupt, but uses modest
fibres so the CPU backend reaches a durable boundary quickly. Signal delivery
is synchronized with the worker's operator messages rather than machine-speed
dependent delays. The test verifies those messages and the exact incomplete
completion sent over the real HTTP client path.
"""

from __future__ import annotations

import http.server
import json
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time


PAIR_SUM_COUNT = 511
MIDDLE_BYTE_COUNT = 256


def group_for(outer: int, middle: int, inner: int, centre: int) -> int:
    return (((outer * PAIR_SUM_COUNT) + middle) * PAIR_SUM_COUNT + inner) * 256 + centre


class ApiState:
    def __init__(self) -> None:
        self.work_issued = threading.Event()
        self.completion = threading.Event()
        self.completion_body: dict[str, object] | None = None


class WorkerApiHandler(http.server.BaseHTTPRequestHandler):
    server: "WorkerApiServer"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def read_json(self) -> dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def send_json(self, status: int, body: dict[str, object]) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_PUT(self) -> None:
        self.read_json()
        self.send_json(201, {})

    def do_POST(self) -> None:
        body = self.read_json()
        if self.path.endswith("/nodes"):
            self.send_json(201, {})
            return
        if self.path.endswith("/benchmark"):
            self.send_json(200, {})
            return
        if self.path.endswith("/work"):
            first_group = group_for(10, 10, 10, 0)
            # Varying the centre byte produces exactly 256 consecutive fibres;
            # each has 11 choices for all three mirrored byte pairs. This is
            # long enough to signal a release worker but keeps an instrumented
            # backend's next durable fibre boundary prompt.
            end_group = first_group + MIDDLE_BYTE_COUNT
            candidate_count = MIDDLE_BYTE_COUNT * 11 * 11 * 11
            self.server.state.work_issued.set()
            self.send_json(201, {"assignment": {
                "assignment_id": "00000000-0000-4000-8000-000000000001",
                "work_unit_id": "00000000-0000-4000-8000-000000000002",
                "campaign_id": "00000000-0000-4000-8000-000000000003",
                "campaign_version": 1,
                "target": "ffffffffffffffff",
                "first_group": first_group,
                "end_group": end_group,
                "candidate_count": candidate_count,
                "generator_version": 1,
                "lease_expires_at": "2099-01-01T00:00:00+00:00",
                "heartbeat_interval_seconds": 60,
            }})
            return
        if self.path.endswith("/heartbeat"):
            self.send_json(200, {})
            return
        if self.path.endswith("/completion"):
            self.server.state.completion_body = body
            self.server.state.completion.set()
            self.send_json(201, {})
            return
        self.send_json(404, {"error": "unexpected test endpoint"})


class WorkerApiServer(http.server.ThreadingHTTPServer):
    def __init__(self, state: ApiState) -> None:
        super().__init__(("127.0.0.1", 0), WorkerApiHandler)
        self.state = state


def wait_for_assignment_request(
        process: subprocess.Popen[bytes], state: ApiState, timeout: float) -> None:
    """Wait for work issuance while retaining an early worker failure."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if state.work_issued.wait(0.1):
            return
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise RuntimeError(
                f"worker exited before requesting an assignment\n"
                f"stdout:\n{decode_output(stdout)}\n"
                f"stderr:\n{decode_output(stderr)}"
            )
    process.kill()
    raise RuntimeError("worker did not request an assignment before the timeout")


def wait_for_stderr_message(
        process: subprocess.Popen[bytes], expected: str, timeout: float) -> bytes:
    """Collect stderr through an expected line without relying on fixed delays."""

    if process.stderr is None:
        raise RuntimeError("worker stderr is not available")

    captured_lines: list[bytes] = []
    expected_bytes = expected.encode("utf-8")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        readable, _, _ = select.select([process.stderr], [], [], remaining)
        if not readable:
            break

        line = process.stderr.readline()
        if not line:
            stdout, stderr = process.communicate()
            captured = b"".join(captured_lines) + stderr
            raise RuntimeError(
                f"worker exited before reporting {expected!r}\n"
                f"stdout:\n{decode_output(stdout)}\n"
                f"stderr:\n{decode_output(captured)}"
            )
        captured_lines.append(line)
        if expected_bytes in line:
            return b"".join(captured_lines)

    process.kill()
    stdout, stderr = process.communicate()
    captured = b"".join(captured_lines) + stderr
    raise RuntimeError(
        f"worker did not report {expected!r} before the timeout\n"
        f"stdout:\n{decode_output(stdout)}\n"
        f"stderr:\n{decode_output(captured)}"
    )


def decode_output(output: bytes) -> str:
    """Decode worker output while preserving malformed bytes for diagnostics."""

    return output.decode("utf-8", errors="replace")


def main() -> int:
    if len(sys.argv) != 2:
        raise RuntimeError("expected the keysearcher_worker executable path")
    state = ApiState()
    server = WorkerApiServer(state)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        with tempfile.TemporaryDirectory() as temporary_directory:
            command = [
                sys.argv[1],
                "--server", f"http://127.0.0.1:{server.server_port}",
                "--state-dir", temporary_directory,
                "--backend", "cpu",
                "--cpu-threads", "1",
                "--cpu-min-rate", "0",
                "--once",
            ]
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            wait_for_assignment_request(process, state, 30)

            stderr = wait_for_stderr_message(process, "Received assignment", 30)
            process.send_signal(signal.SIGTERM)
            stderr += wait_for_stderr_message(
                process, "Shutdown requested; finishing current work", 30)
            process.send_signal(signal.SIGTERM)
            stderr += wait_for_stderr_message(
                process, "Second shutdown request received", 30)
            stdout, remaining_stderr = process.communicate(timeout=30)
            stderr += remaining_stderr

        stdout_text = decode_output(stdout)
        stderr_text = decode_output(stderr)

        if process.returncode != 0:
            raise RuntimeError(
                f"worker exited with {process.returncode}\n"
                f"stdout:\n{stdout_text}\nstderr:\n{stderr_text}")
        if not state.completion.is_set() or state.completion_body is None:
            raise RuntimeError("worker did not report its abandoned assignment")
        if state.completion_body.get("outcome") != "execution_error":
            raise RuntimeError(
                f"unexpected completion: {state.completion_body}\n"
                f"stdout:\n{stdout_text}\nstderr:\n{stderr_text}"
            )
        if not isinstance(state.completion_body.get("candidates_tested"), int):
            raise RuntimeError(f"completion lacks a candidate count: {state.completion_body}")
        if "Shutdown requested; finishing current work" not in stderr_text:
            raise RuntimeError(f"first signal was not acknowledged:\n{stderr_text}")
        if "Second shutdown request received" not in stderr_text:
            raise RuntimeError(f"second signal was not acknowledged:\n{stderr_text}")
        if "Shutdown complete." not in stderr_text:
            raise RuntimeError(f"clean shutdown was not confirmed:\n{stderr_text}")
        if stderr_text.count("Node UUID: ") != 1:
            raise RuntimeError(
                "worker did not report exactly one node UUID:\n"
                f"{stderr_text}"
            )
        if "Received assignment 00000000-0000-4000-8000-000000000001" not in stderr_text:
            raise RuntimeError(f"assignment start was not reported:\n{stderr_text}")
        if "Released assignment 00000000-0000-4000-8000-000000000001" not in stderr_text:
            raise RuntimeError(f"assignment release was not reported:\n{stderr_text}")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
