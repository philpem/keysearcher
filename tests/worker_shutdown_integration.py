#!/usr/bin/env python3
"""Exercise two-stage shutdown against a small in-process worker API.

The assignment is deliberately much larger than the delay before signalling,
but uses modest fibres so the CPU backend reaches a durable boundary quickly.
The test verifies the observable process messages and the exact incomplete
completion sent over the real HTTP client path.
"""

from __future__ import annotations

import http.server
import json
import pathlib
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
        process: subprocess.Popen[str], state: ApiState, timeout: float) -> None:
    """Wait for work issuance while retaining an early worker failure."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if state.work_issued.wait(0.1):
            return
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise RuntimeError(
                f"worker exited before requesting an assignment\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )
    process.kill()
    raise RuntimeError("worker did not request an assignment before the timeout")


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
                "--state", str(pathlib.Path(temporary_directory) / "worker.db"),
                "--backend", "cpu",
                "--cpu-threads", "1",
                "--cpu-min-rate", "0",
                "--once",
            ]
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            wait_for_assignment_request(process, state, 30)

            time.sleep(0.05)
            process.send_signal(signal.SIGTERM)
            time.sleep(0.05)
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=30)

        if process.returncode != 0:
            raise RuntimeError(
                f"worker exited with {process.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}")
        if not state.completion.is_set() or state.completion_body is None:
            raise RuntimeError("worker did not report its abandoned assignment")
        if state.completion_body.get("outcome") != "execution_error":
            raise RuntimeError(f"unexpected completion: {state.completion_body}")
        if not isinstance(state.completion_body.get("candidates_tested"), int):
            raise RuntimeError(f"completion lacks a candidate count: {state.completion_body}")
        if "Shutdown requested; finishing current work" not in stderr:
            raise RuntimeError(f"first signal was not acknowledged:\n{stderr}")
        if "Second shutdown request received" not in stderr:
            raise RuntimeError(f"second signal was not acknowledged:\n{stderr}")
        if "Shutdown complete." not in stderr:
            raise RuntimeError(f"clean shutdown was not confirmed:\n{stderr}")
        if "Received assignment 00000000-0000-4000-8000-000000000001" not in stderr:
            raise RuntimeError(f"assignment start was not reported:\n{stderr}")
        if "Released assignment 00000000-0000-4000-8000-000000000001" not in stderr:
            raise RuntimeError(f"assignment release was not reported:\n{stderr}")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
