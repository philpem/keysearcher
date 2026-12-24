#!/usr/bin/env python3
"""Verify that a bounded campaign drains automatically and exits cleanly."""

from __future__ import annotations

import http.server
import json
import subprocess
import sys
import tempfile
import threading
import time


class WorkerApiHandler(http.server.BaseHTTPRequestHandler):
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
        elif self.path.endswith("/profile-claim"):
            self.send_json(404, {})
        elif self.path.endswith("/benchmark"):
            self.send_json(200, {})
        elif self.path.endswith("/work"):
            maximum = body.get("maximum_assignment_seconds")
            if not isinstance(maximum, int) or maximum <= 0 or maximum > 1:
                self.send_json(400, {"error": "invalid runtime hint"})
                return
            self.send_json(200, {})
        else:
            self.send_json(404, {"error": "unexpected test endpoint"})


def main() -> int:
    if len(sys.argv) != 2:
        raise RuntimeError("expected the keysearcher_worker executable path")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), WorkerApiHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        with tempfile.TemporaryDirectory() as state_directory:
            started = time.monotonic()
            # This fixture tests process lifetime rather than CPU admission.
            # The portable macOS backend is intentionally below the normal
            # campaign-rate threshold on hosted runners.
            result = subprocess.run(
                [
                    sys.argv[1],
                    "--server",
                    f"http://127.0.0.1:{server.server_port}",
                    "--state-dir",
                    state_directory,
                    "--no-gpus",
                    "--cpu-threads",
                    "1",
                    "--cpu-min-rate",
                    "0",
                    "--max-run-time",
                    "1",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            elapsed = time.monotonic() - started

        if result.returncode != 0:
            raise RuntimeError(
                f"bounded worker exited with {result.returncode}\n"
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        for expected in (
            "Maximum run time: 1 second",
            "Maximum run time reached; finishing current work.",
            "Shutdown complete.",
        ):
            if expected not in result.stderr:
                raise RuntimeError(
                    f"bounded worker omitted {expected!r}\nstderr:\n{result.stderr}"
                )
        if elapsed >= 30:
            raise RuntimeError(f"bounded worker took {elapsed:.1f} seconds to exit")
        return 0
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
