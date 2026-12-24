#!/usr/bin/env python3
"""Verify durable assignment completion across outages and process restarts.

The fixture removes the listening socket immediately after issuing work. The
worker must finish and checkpoint the assignment while no server exists. A new
process then reopens the state, waits through an unavailable registration path,
and submits candidate evidence before an exactly replayed completion when the
same origin returns. A second scenario resumes a seeded partial assignment and
verifies that its completion includes active time from the previous process.
The final work poll also verifies interruptible idle drain.
"""

from __future__ import annotations

import contextlib
import http.server
import json
import pathlib
import select
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator


# Enough complete fibres to observe durable progress, while remaining practical
# under AddressSanitizer's deliberately slow CPU-search instrumentation.
GROUP_COUNT = 16
STALE_BENCHMARK_KEY = "00000000-0000-4000-8000-000000000009"
STALE_BENCHMARK_BODY = {"candidates_per_second": 987654321}
RESUMED_ELAPSED_MS = 123456


class ApiState:
    def __init__(self) -> None:
        self.first_work = threading.Event()
        self.completion = threading.Event()
        self.second_work = threading.Event()
        self.inactive_rejection = threading.Event()
        self.fresh_work_after_rejection = threading.Event()
        self.reject_assignment_evidence = False
        self.return_no_work_after_rejection = False
        self.requests: list[str] = []
        self.executor_bodies: list[dict[str, object]] = []
        self.executor_path: str | None = None
        self.benchmark_attempts: list[tuple[str | None, dict[str, object]]] = []
        self.candidate_body: dict[str, object] | None = None
        self.completion_attempts: list[tuple[str | None, dict[str, object]]] = []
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
        self.send_json(200, {
            "assignment_id": "00000000-0000-4000-8000-000000000001",
            "state": "leased",
        })

    def do_PUT(self) -> None:
        body = self.read_json()
        self.server.state.executor_bodies.append(body)
        self.server.state.executor_path = self.path
        self.server.state.record(self.path)
        self.send_json(201, {})

    def do_POST(self) -> None:
        body = self.read_json()
        state = self.server.state
        state.record(self.path)
        if self.path.endswith("/nodes"):
            self.send_json(201, {})
        elif self.path.endswith("/profile-claim"):
            node_id = self.path.split("/nodes/", 1)[1].split("/", 1)[0]
            self.send_json(200, {
                "profile_path": (
                    f"/nodes/{node_id}/profile?token=owner-secret"
                )
            })
        elif self.path.endswith("/benchmark"):
            state.benchmark_attempts.append(
                (self.headers.get("Idempotency-Key"), body))
            self.send_json(200, {})
        elif self.path.endswith("/work") and not state.first_work.is_set():
            state.first_work.set()
            self.send_json(201, {"assignment": {
                "assignment_id": "00000000-0000-4000-8000-000000000001",
                "work_unit_id": "00000000-0000-4000-8000-000000000002",
                "campaign_id": "00000000-0000-4000-8000-000000000003",
                "campaign_version": 1,
                # Group zero contains the known all-zero key. The following
                # centre-byte groups each contain one candidate as well.
                "target": "eef6b057f92c7692",
                "first_group": 0,
                "end_group": GROUP_COUNT,
                "candidate_count": GROUP_COUNT,
                "generator_version": 1,
                "lease_expires_at": "2099-01-01T00:00:00+00:00",
                "heartbeat_interval_seconds": 1,
            }})
            # Close only the listening socket. The accepted work response can
            # finish, but candidate and heartbeat connections must fail.
            self.server.socket.close()
        elif self.path.endswith("/candidates"):
            state.candidate_body = body
            self.send_json(201, {})
        elif self.path.endswith("/heartbeat"):
            if state.reject_assignment_evidence:
                state.inactive_rejection.set()
                self.send_json(409, {
                    "code": "assignment_not_active",
                    "status": 409,
                    "title": "Assignment is not active",
                    "type": "about:blank#assignment_not_active",
                })
            else:
                self.send_json(200, {})
        elif self.path.endswith("/completion"):
            state.completion_attempts.append(
                (self.headers.get("Idempotency-Key"), body))
            if len(state.completion_attempts) == 1:
                # Model the ambiguous case where the server accepted the body
                # but the response disappeared. The retry must be byte-identical.
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            state.completion.set()
            self.send_json(201, {})
        elif self.path.endswith("/work"):
            if state.return_no_work_after_rejection:
                state.fresh_work_after_rejection.set()
                self.send_json(200, {})
            else:
                state.second_work.set()
                # Leave the worker in its long-lived idle reconnect state. The
                # first signal must interrupt that wait and exit normally.
                self.server.socket.close()
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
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
                evidence = connection.execute(
                    "SELECT kind FROM assignment_evidence "
                    "WHERE acknowledged=0 ORDER BY kind"
                ).fetchall()
            if row == (GROUP_COUNT,) and (0,) in evidence and (2,) in evidence:
                return
        except sqlite3.Error:
            pass
        time.sleep(0.05)
    raise RuntimeError("worker did not finish its durable checkpoint during outage")


def wait_for_stderr_message(
    process: subprocess.Popen[str], expected: str, timeout: float
) -> str:
    """Consume operator records until a state transition is observed."""
    if process.stderr is None:
        raise RuntimeError("worker standard error was not captured")
    deadline = time.monotonic() + timeout
    captured = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise RuntimeError(
                f"worker exited before reporting {expected!r}\n"
                f"stdout:\n{stdout}\nstderr:\n{captured + stderr}"
            )
        readable, _, _ = select.select([process.stderr], [], [], 0.1)
        if not readable:
            continue
        line = process.stderr.readline()
        captured += line
        if expected in line:
            return captured
    raise RuntimeError(
        f"worker did not report {expected!r} within {timeout}s\n{captured}"
    )


@contextlib.contextmanager
def registered_recovery_worker(
    executable: str,
) -> Iterator[tuple[ApiState, pathlib.Path, list[str]]]:
    """Create a registered worker database and a recovery-only API server."""
    state = ApiState()
    state.first_work.set()
    server = WorkerApiServer(("127.0.0.1", 0), state)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        with tempfile.TemporaryDirectory() as temporary:
            database = pathlib.Path(temporary) / "worker.db"
            base_command = [
                executable, "--server", f"http://127.0.0.1:{server.server_port}",
                "--state", str(database), "--backend", "cpu", "--cpu-threads", "1",
                "--cpu-min-rate", "0",
            ]
            subprocess.run(
                [*base_command, "--register-only"], check=True,
                capture_output=True, text=True, timeout=30,
            )
            yield state, database, base_command
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()


def verify_cumulative_resume_timing(executable: str) -> None:
    """Resume known durable progress and verify candidate/time pairing."""
    with registered_recovery_worker(executable) as (state, database, base_command):
        # Seed the exact checkpoint that a previous process would have written
        # after completing half of this one-candidate-per-group assignment. Its
        # known match has already been acknowledged.
        with sqlite3.connect(database) as connection:
            connection.execute(
                "INSERT INTO assignment("
                "singleton, assignment_id, work_unit_id, campaign_id, "
                "campaign_version, generator_version, lease_expires_at, "
                "first_group, end_group, candidate_count, heartbeat_seconds, "
                "target, groups_completed, candidates_tested, candidates_found, "
                "elapsed_ms) VALUES(1, ?, ?, ?, 1, 1, ?, 0, ?, ?, 1, ?, ?, ?, 1, ?)",
                (
                    "00000000-0000-4000-8000-000000000001",
                    "00000000-0000-4000-8000-000000000002",
                    "00000000-0000-4000-8000-000000000003",
                    "2099-01-01T00:00:00+00:00",
                    GROUP_COUNT,
                    GROUP_COUNT,
                    bytes.fromhex("eef6b057f92c7692"),
                    GROUP_COUNT // 2,
                    GROUP_COUNT // 2,
                    RESUMED_ELAPSED_MS,
                ),
            )
        completed = subprocess.run(
            [*base_command, "--once"], capture_output=True, text=True,
            timeout=30,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "resumed worker failed\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
        if len(state.completion_attempts) < 2 or \
                state.completion_attempts[0] != state.completion_attempts[1]:
            raise RuntimeError(
                "resumed completion was not replayed exactly: "
                f"{state.completion_attempts}"
            )
        completion = state.completion_attempts[0][1]
        if completion.get("candidates_tested") != GROUP_COUNT:
            raise RuntimeError(
                f"resumed completion reported incorrect coverage: {completion}"
            )
        elapsed_ms = completion.get("elapsed_ms")
        if not isinstance(elapsed_ms, int) or elapsed_ms < RESUMED_ELAPSED_MS:
            raise RuntimeError(
                f"resumed completion omitted accumulated active time: {completion}"
            )


def verify_legacy_partial_assignment_released(executable: str) -> None:
    """Reject a rate sample when migrated progress has no prior timing."""
    with registered_recovery_worker(executable) as (state, database, base_command):
        # Recreate the v0.8.1 assignment schema so opening the worker state
        # exercises the real migration rather than inserting an artificial
        # NULL into the new NOT NULL column.
        with sqlite3.connect(database) as connection:
            connection.executescript(
                "DROP TABLE assignment;"
                "CREATE TABLE assignment("
                "singleton INTEGER PRIMARY KEY CHECK (singleton = 1),"
                "assignment_id TEXT NOT NULL, work_unit_id TEXT NOT NULL,"
                "campaign_id TEXT NOT NULL, campaign_version INTEGER NOT NULL,"
                "generator_version INTEGER NOT NULL, lease_expires_at TEXT NOT NULL,"
                "first_group INTEGER NOT NULL, end_group INTEGER NOT NULL,"
                "candidate_count INTEGER NOT NULL, heartbeat_seconds INTEGER NOT NULL,"
                "target BLOB NOT NULL, groups_completed INTEGER NOT NULL DEFAULT 0,"
                "candidates_tested INTEGER NOT NULL DEFAULT 0,"
                "candidates_found INTEGER NOT NULL DEFAULT 0);"
            )
            connection.execute(
                "INSERT INTO assignment VALUES(1, ?, ?, ?, 1, 1, ?, 0, ?, ?, 1, ?, ?, ?, 1)",
                (
                    "00000000-0000-4000-8000-000000000001",
                    "00000000-0000-4000-8000-000000000002",
                    "00000000-0000-4000-8000-000000000003",
                    "2099-01-01T00:00:00+00:00",
                    GROUP_COUNT,
                    GROUP_COUNT,
                    bytes.fromhex("eef6b057f92c7692"),
                    GROUP_COUNT // 2,
                    GROUP_COUNT // 2,
                ),
            )
        completed = subprocess.run(
            [*base_command, "--once"], capture_output=True, text=True,
            timeout=30,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                "legacy-resume worker failed\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
        # The bounded release path deliberately retains state after an
        # ambiguous response. A second process must replay the identical
        # execution-error completion and then clear the assignment.
        replayed = subprocess.run(
            [*base_command, "--once"], capture_output=True, text=True,
            timeout=30,
        )
        if replayed.returncode != 0:
            raise RuntimeError(
                "legacy-release replay failed\n"
                f"stdout:\n{replayed.stdout}\nstderr:\n{replayed.stderr}"
            )
        combined_stderr = completed.stderr + replayed.stderr
        if "prior active search time is unavailable" not in combined_stderr:
            raise RuntimeError(
                "worker did not explain the legacy assignment release:\n"
                f"{combined_stderr}"
            )
        if len(state.completion_attempts) < 2 or \
                state.completion_attempts[0] != state.completion_attempts[1]:
            raise RuntimeError(
                "legacy release was not replayed exactly: "
                f"{state.completion_attempts}"
            )
        completion = state.completion_attempts[0][1]
        if completion.get("outcome") != "execution_error" or \
                completion.get("candidates_tested") != GROUP_COUNT // 2:
            raise RuntimeError(
                f"legacy partial assignment produced a rate-bearing completion: {completion}"
            )


def verify_inactive_assignment_discarded(executable: str) -> None:
    """Drop terminal assignment state and continue to a fresh work poll."""
    with registered_recovery_worker(executable) as (state, database, base_command):
        state.reject_assignment_evidence = True
        state.return_no_work_after_rejection = True
        assignment_id = "00000000-0000-4000-8000-000000000001"
        assignment_path = (
            "/api/worker/v1/nodes/00000000-0000-4000-8000-000000000001/"
            f"assignments/{assignment_id}"
        )
        with sqlite3.connect(database) as connection:
            connection.execute(
                "INSERT INTO assignment("
                "singleton, assignment_id, work_unit_id, campaign_id, "
                "campaign_version, generator_version, lease_expires_at, "
                "first_group, end_group, candidate_count, heartbeat_seconds, "
                "target, groups_completed, candidates_tested, candidates_found, "
                "elapsed_ms) VALUES(1, ?, ?, ?, 1, 1, ?, 0, ?, ?, 1, ?, ?, ?, 0, ?)",
                (
                    assignment_id,
                    "00000000-0000-4000-8000-000000000002",
                    "00000000-0000-4000-8000-000000000003",
                    "2099-01-01T00:00:00+00:00",
                    GROUP_COUNT,
                    GROUP_COUNT,
                    bytes.fromhex("eef6b057f92c7692"),
                    GROUP_COUNT // 2,
                    GROUP_COUNT // 2,
                    RESUMED_ELAPSED_MS,
                ),
            )
            connection.execute(
                "INSERT INTO assignment_evidence("
                "operation, assignment_id, kind, evidence_key, idempotency_key, "
                "method, path, body) VALUES(?, ?, 1, 'latest', ?, 'POST', ?, ?)",
                (
                    f"heartbeat:{assignment_id}",
                    assignment_id,
                    "00000000-0000-4000-8000-000000000004",
                    f"{assignment_path}/heartbeat",
                    json.dumps({"groups_completed": GROUP_COUNT // 2}),
                ),
            )
        process = subprocess.Popen(
            base_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            captured_stderr = wait_for_stderr_message(
                process, "Discarded inactive assignment", 30
            )
            if not state.inactive_rejection.is_set() or \
                    not state.fresh_work_after_rejection.wait(30):
                raise RuntimeError(
                    "worker did not reject stale evidence then request fresh work\n"
                    f"stderr:\n{captured_stderr}"
                )
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=10)
            stderr = captured_stderr + stderr
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode != 0:
            raise RuntimeError(
                "inactive-assignment recovery failed\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}"
            )
        with sqlite3.connect(database) as connection:
            assignments = connection.execute(
                "SELECT COUNT(*) FROM assignment"
            ).fetchone()
            evidence = connection.execute(
                "SELECT COUNT(*) FROM assignment_evidence"
            ).fetchone()
        if assignments != (0,) or evidence != (0,):
            raise RuntimeError(
                "inactive assignment or evidence remained durable: "
                f"assignments={assignments}, evidence={evidence}"
            )
        if "Discarded inactive assignment" not in stderr:
            raise RuntimeError(
                "worker did not explain inactive assignment recovery:\n"
                f"{stderr}"
            )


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
            command = [
                sys.argv[1], "--server", f"http://127.0.0.1:{port}",
                "--state", str(database), "--backend", "cpu", "--cpu-threads", "1",
                "--cpu-min-rate", "0",
            ]
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if not state.first_work.wait(30):
                raise RuntimeError("worker did not receive the test assignment")
            first_server.shutdown()
            first_server.server_close()
            first_thread.join()

            wait_for_checkpoint(database, process)
            if process.poll() is not None:
                raise RuntimeError("worker did not remain alive after checkpointing")

            # Simulate a host failure after candidate and completion evidence
            # are durable but before either can reach the server.
            process.kill()
            first_stdout, first_stderr = process.communicate(timeout=10)
            assert state.executor_path is not None
            with sqlite3.connect(database) as connection:
                connection.execute(
                    "INSERT INTO outbox(operation, idempotency_key, method, path, body) "
                    "VALUES('benchmark', ?, 'POST', ?, ?)",
                    (
                        STALE_BENCHMARK_KEY,
                        state.executor_path + "/benchmark",
                        json.dumps(STALE_BENCHMARK_BODY),
                    ),
                )
            process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            # Synchronize with the outer reconnect state rather than startup
            # timing, which differs substantially under full instrumentation.
            offline_stderr = wait_for_stderr_message(
                process, "Control plane unavailable; waiting to reconnect.", 45
            )

            replacement = WorkerApiServer(("127.0.0.1", port), state)
            replacement_thread = threading.Thread(
                target=replacement.serve_forever, daemon=True)
            replacement_thread.start()
            if not state.completion.wait(30) or not state.second_work.wait(30):
                if process.poll() is not None:
                    stdout, stderr = process.communicate()
                else:
                    stdout, stderr = "<still running>", "<still running>"
                raise RuntimeError(
                    "worker did not replay completion then request work\n"
                    f"requests: {state.requests}\nstdout:\n{stdout}\nstderr:\n{stderr}")
            # The normal four short attempts use 1+2+4 second delays. Wait for
            # them to finish so SIGTERM exercises the interruptible outer wait.
            time.sleep(8)
            shutdown_started = time.monotonic()
            process.send_signal(signal.SIGTERM)
            stdout, stderr = process.communicate(timeout=10)
            stdout = first_stdout + stdout
            stderr = first_stderr + offline_stderr + stderr
            if time.monotonic() - shutdown_started > 3:
                raise RuntimeError("idle reconnect wait did not stop promptly")

        if process.returncode != 0:
            raise RuntimeError(
                f"worker exited with {process.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}")
        profile_url_prefix = (
            f"Name this contributor node: http://127.0.0.1:{port}/nodes/"
        )
        if (profile_url_prefix not in stderr or
                "/profile?token=owner-secret" not in stderr):
            raise RuntimeError("worker did not report the node profile link")
        if not state.executor_bodies:
            raise RuntimeError("worker did not register an executor")
        with state.lock:
            benchmark_attempts = list(state.benchmark_attempts)
        if any(
            key == STALE_BENCHMARK_KEY or body == STALE_BENCHMARK_BODY
            for key, body in benchmark_attempts
        ):
            raise RuntimeError(
                f"worker replayed a stale benchmark after restart: {benchmark_attempts}"
            )
        if len(benchmark_attempts) < 2:
            raise RuntimeError(
                "worker did not submit a fresh benchmark after restart: "
                f"{benchmark_attempts}"
            )
        for registration in state.executor_bodies:
            hardware_model = registration.get("hardware_model")
            if not isinstance(hardware_model, str) or not hardware_model:
                raise RuntimeError(
                    f"worker omitted its hardware model: {registration}")
            if len(hardware_model) > 80 or "\n" in hardware_model:
                raise RuntimeError(
                    f"worker reported an unsafe hardware model: {hardware_model!r}")
        with state.lock:
            candidate_index = next(
                index for index, path in enumerate(state.requests)
                if path.endswith("/candidates"))
            completion_index = next(
                index for index, path in enumerate(state.requests)
                if path.endswith("/completion"))
            later_work_index = next(
                index for index, path in enumerate(state.requests[completion_index + 1:],
                                                    completion_index + 1)
                if path.endswith("/work"))
        if not candidate_index < completion_index < later_work_index:
            raise RuntimeError("candidate, completion and new work were misordered")
        if state.candidate_body != {"candidate": "00000000000000"}:
            raise RuntimeError(f"unexpected retained candidate: {state.candidate_body}")
        if len(state.completion_attempts) < 2 or \
                state.completion_attempts[0] != state.completion_attempts[1]:
            raise RuntimeError(
                f"ambiguous completion was not replayed exactly: "
                f"{state.completion_attempts}")
        if state.completion_attempts[0][1].get("outcome") != "candidate_reported":
            raise RuntimeError(f"completion omitted its candidate evidence: "
                               f"{state.completion_attempts[0][1]}")
        if "Control plane unavailable" not in stderr or \
                "Control plane connection restored" not in stderr:
            raise RuntimeError(f"worker did not report outage transitions:\n{stderr}")
        node_lines = [
            line for line in stderr.splitlines()
            if line.startswith("Node UUID: ")
        ]
        if len(node_lines) != 2 or len(set(node_lines)) != 1:
            raise RuntimeError(
                "worker did not report one stable node UUID per process:\n"
                f"{stderr}"
            )
        expected_messages = (
            "Received assignment 00000000-0000-4000-8000-000000000001",
            "Server acknowledged candidate 00000000000000.",
            "Submitted retained completion for assignment "
            "00000000-0000-4000-8000-000000000001.",
        )
        for expected in expected_messages:
            if expected not in stderr:
                raise RuntimeError(
                    f"worker lifecycle output omitted {expected!r}:\n{stderr}"
                )
        verify_cumulative_resume_timing(sys.argv[1])
        verify_legacy_partial_assignment_released(sys.argv[1])
        verify_inactive_assignment_discarded(sys.argv[1])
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
