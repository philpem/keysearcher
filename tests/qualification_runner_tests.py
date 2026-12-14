"""Regression tests for packaged-artifact qualification and evidence privacy."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys
import tarfile
import tempfile
import unittest


SCRIPT = pathlib.Path(__file__).parents[1] / "scripts" / "qualify-release.py"
SPEC = importlib.util.spec_from_file_location("qualify_release", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load qualification runner")
qualify_release = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = qualify_release
SPEC.loader.exec_module(qualify_release)

SOURCE_REVISION = "1" * 40
LOCAL_GPU_ID = "GPU-01234567-89ab-cdef-0123-456789abcdef"


def self_test_document(backend_kind: str) -> dict:
    conformance = {
        "smoke": {
            "positive": {"candidates_tested": 1, "candidates_found": 1},
            "negative": {"candidates_tested": 1, "candidates_found": 0},
        },
        "maximum_fibre": {
            "positive": {
                "candidates_tested": qualify_release.MAXIMUM_FIBRE_CANDIDATES,
                "candidates_found": 1,
            },
            "negative": {"candidates_tested": 1, "candidates_found": 0},
        },
    }
    return {
        "schema_version": 1,
        "worker_version": "0.8.0",
        "executors": [
            {
                "backend_kind": backend_kind,
                "backend_version": f"{backend_kind}-provider-v1",
                "configuration_fingerprint": f"{backend_kind}-class-v1",
                "status": "pass",
                "smoke": None,
                "randomized": None,
                "conformance": conformance,
                "error": None,
            }
        ],
    }


def create_release_archive(
    directory: pathlib.Path, document: dict | None, exit_status: int = 0
) -> pathlib.Path:
    root = directory / "keysearcher-test-linux-x86_64"
    root.mkdir()
    (root / "SOURCE_REVISION").write_text(SOURCE_REVISION + "\n", encoding="ascii")
    (root / "RELEASE_PROFILE").write_text(
        "core-linux-x86_64\n", encoding="ascii"
    )
    executable = root / "keysearcher-linux-x86_64"
    output = json.dumps(document) if document is not None else ""
    executable.write_text(
        "#!/bin/sh\n" + f"printf '%s\\n' '{output}'\nexit {exit_status}\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    archive = directory / "release.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        package.add(root, arcname=root.name)
    return archive


def arguments(
    archive: pathlib.Path, report: pathlib.Path, backend_kind: str = "cuda"
):
    return qualify_release.Arguments(
        archive=archive,
        backend_kind=backend_kind,
        runtime_label="580.196.07",
        report=report,
        soak_seconds=0,
        iteration_timeout_seconds=10,
        gpu_id=LOCAL_GPU_ID if backend_kind in {"hip", "sycl"} else None,
        fpga="qualification=uart:/dev/test-fpga" if backend_kind == "fpga" else None,
        cpu_threads=1,
    )


def collect_keys(value):
    """Yield every object key from a parsed report."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from collect_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from collect_keys(child)


class QualificationRunnerTests(unittest.TestCase):
    def test_report_binds_exact_archive_digest_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, self_test_document("cuda"))
            report_path = directory / "report.json"
            expected_digest = hashlib.sha256(archive.read_bytes()).hexdigest()

            self.assertEqual(qualify_release.qualify(arguments(archive, report_path)), 0)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "pass")
            self.assertEqual(report["qualification_state"], "hardware-conformance-tested")
            self.assertEqual(report["artifact"]["sha256"], expected_digest)
            self.assertEqual(report["artifact"]["source_revision"], SOURCE_REVISION)
            self.assertEqual(report["artifact"]["profile"], "core-linux-x86_64")
            self.assertEqual(report["artifact"]["worker_version"], "0.8.0")
            self.assertEqual(report["tests"][0]["name"], "backend-conformance")

    def test_missing_requested_backend_is_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, self_test_document("cpu"))
            report_path = directory / "report.json"

            self.assertEqual(qualify_release.qualify(arguments(archive, report_path)), 1)

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["qualification_state"], "compile-tested")
            self.assertEqual(report["failure"]["category"], "QualificationError")

    def test_subprocess_failure_is_recorded_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, None, exit_status=3)
            report_path = directory / "report.json"

            self.assertEqual(qualify_release.qualify(arguments(archive, report_path)), 1)

            report_text = report_path.read_text(encoding="utf-8")
            report = json.loads(report_text)
            self.assertEqual(report["status"], "fail")
            self.assertNotIn(str(directory), report_text)

    def test_local_selection_and_forbidden_identity_fields_are_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, self_test_document("hip"))
            report_path = directory / "report.json"

            self.assertEqual(
                qualify_release.qualify(arguments(archive, report_path, "hip")), 0
            )

            report_text = report_path.read_text(encoding="utf-8")
            report = json.loads(report_text)
            self.assertNotIn(LOCAL_GPU_ID, report_text)
            self.assertNotIn("/dev/", report_text)
            forbidden_fields = {
                "uuid", "pci_address", "serial_number", "hostname", "username",
                "stable_id", "display_name", "gpu_id", "fpga",
            }

            self.assertTrue(forbidden_fields.isdisjoint(set(collect_keys(report))))

    def test_nonmaximum_gpu_vector_cannot_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            document = self_test_document("cuda")
            document["executors"][0]["conformance"]["maximum_fibre"]["positive"][
                "candidates_tested"
            ] = 1 << 22
            archive = create_release_archive(directory, document)
            report_path = directory / "report.json"

            self.assertEqual(qualify_release.qualify(arguments(archive, report_path)), 1)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "fail")


if __name__ == "__main__":
    unittest.main()
