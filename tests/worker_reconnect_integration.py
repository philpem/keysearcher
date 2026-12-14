#!/usr/bin/env python3
"""Verify durable assignment completion across a real HTTP outage.

The fixture removes the listening socket immediately after issuing work. The
worker must finish and checkpoint the assignment while no server exists, remain
alive, and replay its completion before asking for another assignment when the
same origin returns.
"""

from __future__ import annotations

import http.server
import json
import pathlib
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time


PAIR_SUM_COUNT = 511
GROUP_COUNT = 256


def group_for(outer: int, middle: int, inner: int, centre: int) -> int:
    return (((outer * PAIR_SUM_COUNT) + middle) * PAIR_SUM_COUNT + inner) * 256 + centre


class ApiState:
    def __init__(self) -> None:
        self.first_work = threading.Event()
        self.completion = threading.Event()
        self.second_work = threading.Event()
        self.requests: list[str] = []
        self.lock = threading.Lock()

    def record(self, path: str) -> None:
        with self.lock:
            self.requests.append(path)


class WorkerApiServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], state: ApiState) -> None:
        super().__init__(address, WorkerApiHandler)
        self.state = state


class WorkerApiHandler(http.server.BaseHTTPRequestHandler):
    server: WorkerApiServer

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

    def do_GET(self) -> None:
        self.server.state.record(self.path)
        self.send_json(200, {"state": "leased"})

    def do_PUT(self) -> None:
        self.read_json()
        self.server.state.record(self.path)
        self.send_json(201, {})

    def do_POST(self) -> None:
        self.read_json()
        state = self.server.state
        state.record(self.path)
        if self.path.endswith("/nodes"):
            self.send_json(201, {})
        elif self.path.endswith("/benchmark"):
            self.send_json(200, {})
        elif self.path.endswith("/work") and not state.first_work.is_set():
            first_group = group_for(10, 10, 10, 0)
            state.first_work.set()
            self.send_json(201, {"assignment": {
                "assignment_id": "00000000-0000-4000-8000-000000000001",
                "work_unit_id": "00000000-0000-4000-8000-000000000002",
                "campaign_id": "00000000-0000-4000-8000-000000000003",
                "campaign_version": 1,
                "target": "ffffffffffffffff",
                "first_group": first_group,
                "end_group": first_group + GROUP_COUNT,
                "candidate_count": GROUP_COUNT * 11 * 11 * 11,
                "generator_version": 1,
                "lease_expires_at": "2099-01-01T00:00:00+00:00",
                "heartbeat_interval_seconds": 1,
            }})
        elif self.path.endswith("/heartbeat"):
            self.send_json(200, {})
        elif self.path.endswith("/completion"):
            state.completion.set()
            self.send_json(201, {})
        elif self.path.endswith("/work"):
            state.second_work.set()
            self.send_json(200, {})
        else:
            self.send_json(404, {"error": "unexpected test endpoint"})


def wait_for_checkpoint(database: pathlib.Path, process: subprocess.Popen[str]) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise RuntimeError(
                f"worker exited during outage\nstdout:\n{stdout}\nstderr:\n{stderr}")
        try:
            with sqlite3.connect(database) as connection:
                row = connection.execute(
                    "SELECT groups_completed FROM assignment WHERE singleton=1"
                ).fetchone()
            if row == (GROUP_COUNT,):
                return
        except sqlite3.Error:
            pass
        time.sleep(0.05)
    raise RuntimeError("worker did not finish its durable checkpoint during outage")


def main() -> int:
    if len(sys.argv) != 2:
        raise RuntimeError("expected the keysearcher_worker executable path")
    state = ApiState()
    first_server = WorkerApiServer(("127.0.0.1", 0), state)
    port = first_server.server_port
    first_thread = threading.Thread(target=first_server.serve_forever, daemon=True)
    first_thread.start()
    process: subprocess.Popen[str] | None = None
    replacement: WorkerApiServer | None = None
    replacement_thread: threading.Thread | None = None
    try:
        with tempfile.TemporaryDirectory() as temporary:
            database = pathlib.Path(temporary) / "worker.db"
            process = subprocess.Popen([
                sys.argv[1], "--server", f"http://127.0.0.1:{port}",
                "--state", str(database), "--backend", "cpu", "--cpu-threads", "1",
                "--cpu-min-rate", "0",
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if not state.first_work.wait(30):
                raise RuntimeError("worker did not receive the test assignment")
            first_server.shutdown()
            first_server.server_close()
            first_thread.join()

            wait_for_checkpoint(database, process)
            if process.poll() is not None:
                raise RuntimeError("worker did not remain alive after checkpointing")

            replacement = WorkerApiServer(("127.0.0.1", port), state)
            replacement_thread = threading.Thread(
                target=replacement.serve_forever, daemon=True)
            replacement_thread.start()
            if not state.completion.wait(30) or not state.second_work.wait(30):
                raise RuntimeError("worker did not replay completion then request work")
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=10)

        if process.returncode != 0:
            raise RuntimeError(
                f"worker exited with {process.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}")
        with state.lock:
            completion_index = next(
                index for index, path in enumerate(state.requests)
                if path.endswith("/completion"))
            later_work_index = next(
                index for index, path in enumerate(state.requests[completion_index + 1:],
                                                    completion_index + 1)
                if path.endswith("/work"))
        if later_work_index <= completion_index:
            raise RuntimeError("new work was requested before completion acknowledgement")
        if "Control plane unavailable" not in stderr or \
                "Control plane connection restored" not in stderr:
            raise RuntimeError(f"worker did not report outage transitions:\n{stderr}")
        return 0
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if replacement is not None:
            replacement.shutdown()
            replacement.server_close()
        if replacement_thread is not None:
            replacement_thread.join()
        if first_thread.is_alive():
            first_server.shutdown()
            first_server.server_close()
            first_thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
