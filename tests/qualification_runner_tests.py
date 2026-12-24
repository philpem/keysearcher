"""Regression tests for packaged-artifact qualification and evidence privacy."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import sys
import tarfile
import tempfile
import unittest


ROOT = pathlib.Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "qualify-release.py"
POLICY = ROOT / "packaging" / "release-qualification-policy.json"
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
    (root / "RELEASE_PROFILE").write_text("core-linux-x86_64\n", encoding="ascii")
    (root / "VERSION").write_text("0.8.0\n", encoding="ascii")
    (root / "RELEASE_QUALIFICATION_POLICY.json").write_bytes(POLICY.read_bytes())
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


def arguments(archive: pathlib.Path, report: pathlib.Path, backend_kind: str = "cuda"):
    return qualify_release.Arguments(
        archive=archive,
        backend_kind=backend_kind,
        runtime_label="580.196.07",
        report=report,
        soak_seconds=0,
        iteration_timeout_seconds=10,
        gpu_id=LOCAL_GPU_ID if backend_kind in qualify_release.GPU_BACKENDS else None,
        fpga="qualification=uart:/dev/test-fpga" if backend_kind == "fpga" else None,
        cpu_multi_threads=4,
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
    def test_runtime_label_cannot_contain_a_path_separator(self) -> None:
        self.assertIsNone(
            qualify_release.RUNTIME_VERSION_PATTERN.fullmatch("driver/runtime")
        )

    def test_report_binds_exact_archive_digest_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, self_test_document("cuda"))
            report_path = directory / "report.json"
            expected_digest = hashlib.sha256(archive.read_bytes()).hexdigest()

            self.assertEqual(
                qualify_release.qualify(arguments(archive, report_path)), 0
            )

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "pass")
            self.assertEqual(
                report["qualification_state"], "hardware-conformance-tested"
            )
            self.assertEqual(report["artifact"]["sha256"], expected_digest)
            self.assertEqual(report["artifact"]["source_revision"], SOURCE_REVISION)
            self.assertEqual(report["artifact"]["profile"], "core-linux-x86_64")
            self.assertEqual(report["artifact"]["worker_version"], "0.8.0")
            self.assertEqual(report["schema_version"], 2)
            self.assertEqual(
                report["backend"]["qualification_generation"],
                "cuda-word-bitsliced-v1",
            )
            self.assertEqual(report["tests"][0]["name"], "backend-conformance")
            self.assertEqual(
                report["backend"]["tested_configurations"][0]["name"],
                "selected",
            )

    def test_missing_requested_backend_is_a_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, self_test_document("cpu"))
            report_path = directory / "report.json"

            self.assertEqual(
                qualify_release.qualify(arguments(archive, report_path)), 1
            )

            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "fail")
            self.assertEqual(report["qualification_state"], "compile-tested")
            self.assertEqual(report["failure"]["category"], "QualificationError")

    def test_worker_version_must_match_packaged_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            document = self_test_document("cuda")
            document["worker_version"] = "0.8.1"
            archive = create_release_archive(directory, document)
            report_path = directory / "report.json"

            self.assertEqual(
                qualify_release.qualify(arguments(archive, report_path)), 1
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "fail")

    def test_full_conformance_shape_is_required(self) -> None:
        mutations = (
            ("smoke", "positive", "candidates_tested", 2),
            ("smoke", "positive", "candidates_found", 0),
            ("smoke", "negative", "candidates_tested", 2),
            ("smoke", "negative", "candidates_found", 1),
            ("maximum_fibre", "positive", "candidates_found", 0),
            ("maximum_fibre", "negative", "candidates_tested", 2),
            ("maximum_fibre", "negative", "candidates_found", 1),
        )
        for stage, vector, field, value in mutations:
            with self.subTest(stage=stage, vector=vector, field=field):
                document = self_test_document("cuda")
                document["executors"][0]["conformance"][stage][vector][field] = value
                with self.assertRaises(qualify_release.QualificationError):
                    qualify_release.validate_self_test_document(document, "cuda")

    def test_cpu_matrix_and_cuda_device_selection_commands(self) -> None:
        executable = pathlib.Path("/package/keysearcher-linux-x86_64")
        cpu_arguments = arguments(
            pathlib.Path("release.tar.gz"), pathlib.Path("report"), "cpu"
        )
        cpu_invocations = qualify_release.client_invocations(cpu_arguments, executable)
        self.assertEqual(
            [(item.cpu_implementation, item.cpu_threads) for item in cpu_invocations],
            [("sse2", 1), ("sse2", 4), ("avx2", 1), ("avx2", 4)],
        )
        for invocation in cpu_invocations:
            version = f"cpu-{invocation.cpu_implementation}-bitslice-v1"
            evidence = {
                "backend_version": version,
                "configuration_fingerprint": f"{version}.threads-{invocation.cpu_threads}",
            }
            metadata = qualify_release.configuration_metadata(invocation, evidence)
            self.assertEqual(metadata["cpu_threads"], invocation.cpu_threads)
        invalid_evidence = {
            "backend_version": "cpu-avx2-bitslice-v1",
            "configuration_fingerprint": "cpu-avx2-bitslice-v1.threads-1",
        }
        with self.assertRaises(qualify_release.QualificationError):
            qualify_release.configuration_metadata(cpu_invocations[0], invalid_evidence)
        cuda_arguments = dataclasses.replace(
            arguments(pathlib.Path("release.tar.gz"), pathlib.Path("report")),
            gpu_id=LOCAL_GPU_ID,
        )
        cuda_command = qualify_release.client_invocations(cuda_arguments, executable)[
            0
        ].command
        self.assertIn(LOCAL_GPU_ID, cuda_command)

    def test_archive_rejects_top_level_file_beside_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            root = directory / "root"
            root.mkdir()
            (root / "worker").write_text("worker", encoding="ascii")
            top_level = directory / "unexpected.txt"
            top_level.write_text("unexpected", encoding="ascii")
            archive = directory / "invalid.tar.gz"
            with tarfile.open(archive, "w:gz") as package:
                package.add(root, arcname="root")
                package.add(top_level, arcname="unexpected.txt")
            extraction = directory / "extracted"
            extraction.mkdir()
            with self.assertRaises(qualify_release.QualificationError):
                qualify_release.extract_release_archive(archive, extraction)

    def test_subprocess_failure_is_recorded_without_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, None, exit_status=3)
            report_path = directory / "report.json"

            self.assertEqual(
                qualify_release.qualify(arguments(archive, report_path)), 1
            )

            report_text = report_path.read_text(encoding="utf-8")
            report = json.loads(report_text)
            self.assertEqual(report["status"], "fail")
            self.assertNotIn(str(directory), report_text)

    def test_local_selection_and_forbidden_identity_fields_are_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            archive = create_release_archive(directory, self_test_document("cuda"))
            report_path = directory / "report.json"

            self.assertEqual(
                qualify_release.qualify(arguments(archive, report_path, "cuda")), 0
            )

            report_text = report_path.read_text(encoding="utf-8")
            report = json.loads(report_text)
            self.assertNotIn(LOCAL_GPU_ID, report_text)
            self.assertNotIn("/dev/", report_text)
            forbidden_fields = {
                "uuid",
                "pci_address",
                "serial_number",
                "hostname",
                "username",
                "stable_id",
                "display_name",
                "gpu_id",
                "fpga",
            }

            self.assertTrue(forbidden_fields.isdisjoint(set(collect_keys(report))))

    def test_nonmaximum_gpu_vector_cannot_pass(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = pathlib.Path(temporary)
            document = self_test_document("cuda")
            document["executors"][0]["conformance"]["maximum_fibre"]["positive"][
                "candidates_tested"
            ] = (1 << 22)
            archive = create_release_archive(directory, document)
            report_path = directory / "report.json"

            self.assertEqual(
                qualify_release.qualify(arguments(archive, report_path)), 1
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "fail")


if __name__ == "__main__":
    unittest.main()
