#!/usr/bin/env python3
"""Qualify an exact packaged keysearcher client and write bounded evidence.

The archive digest is the primary subject of the report. The runner extracts it
into a temporary directory, invokes only the packaged worker, and records the
worker's structured self-test evidence. Reports intentionally exclude local
device selection, display names, subprocess output and host identity.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Sequence


POLICY_SCHEMA_VERSION = 2
REPORT_SCHEMA_VERSION = 2
SELF_TEST_SCHEMA_VERSION = 1
MAXIMUM_FIBRE_CANDIDATES = 1 << 24
RELEASE_SOAK_SECONDS = 600
SOURCE_REVISION_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
RUNTIME_VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+:-]{0,95}\Z")
RELEASE_PROFILE_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
GENERATION_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,95}\Z")
GPU_BACKENDS = frozenset({"cuda", "hip", "sycl"})


class QualificationError(RuntimeError):
    """Expected evidence or artifact validation failure."""


@dataclasses.dataclass(frozen=True)
class Arguments:
    archive: pathlib.Path
    backend_kind: str
    runtime_label: str
    report: pathlib.Path
    soak_seconds: int
    iteration_timeout_seconds: int
    gpu_id: str | None
    fpga: str | None
    cpu_multi_threads: int


@dataclasses.dataclass(frozen=True)
class ClientInvocation:
    command: list[str]
    cpu_implementation: str | None = None
    cpu_threads: int | None = None


def parse_arguments(argv: Sequence[str]) -> Arguments:
    parser = argparse.ArgumentParser(
        description="qualify an exact packaged keysearcher release artifact"
    )
    parser.add_argument("archive", type=pathlib.Path)
    parser.add_argument(
        "--backend-kind", required=True, choices=("cpu", "cuda", "hip", "sycl", "fpga")
    )
    parser.add_argument(
        "--runtime-label",
        required=True,
        help="operator-supplied non-identifying runtime version, for example 580.196.07",
    )
    parser.add_argument("--report", required=True, type=pathlib.Path)
    parser.add_argument("--soak-seconds", type=int, default=RELEASE_SOAK_SECONDS)
    parser.add_argument("--iteration-timeout-seconds", type=int, default=900)
    parser.add_argument(
        "--gpu-id",
        help="local stable ID used only for client selection; never written to the report",
    )
    parser.add_argument(
        "--fpga",
        help="NAME=uart:/path selection used only locally; never written to the report",
    )
    parser.add_argument("--cpu-multi-threads", type=int, default=4)
    parsed = parser.parse_args(argv)
    if parsed.soak_seconds < 0:
        parser.error("--soak-seconds must be non-negative")
    if parsed.iteration_timeout_seconds <= 0:
        parser.error("--iteration-timeout-seconds must be positive")
    if not 2 <= parsed.cpu_multi_threads <= 256:
        parser.error("--cpu-multi-threads must be between 2 and 256")
    if not RUNTIME_VERSION_PATTERN.fullmatch(parsed.runtime_label):
        parser.error(
            "--runtime-label must be a version token without spaces or host identity"
        )
    if parsed.backend_kind == "fpga" and parsed.fpga is None:
        parser.error("--fpga is required for FPGA qualification")
    if parsed.backend_kind != "fpga" and parsed.fpga is not None:
        parser.error("--fpga is valid only with --backend-kind fpga")
    if parsed.backend_kind not in GPU_BACKENDS and parsed.gpu_id is not None:
        parser.error("--gpu-id is valid only for CUDA, HIP or SYCL qualification")
    if parsed.archive.resolve() == parsed.report.resolve():
        parser.error("--report must not overwrite the release archive")
    return Arguments(
        archive=parsed.archive,
        backend_kind=parsed.backend_kind,
        runtime_label=parsed.runtime_label,
        report=parsed.report,
        soak_seconds=parsed.soak_seconds,
        iteration_timeout_seconds=parsed.iteration_timeout_seconds,
        gpu_id=parsed.gpu_id,
        fpga=parsed.fpga,
        cpu_multi_threads=parsed.cpu_multi_threads,
    )


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def extract_release_archive(
    archive: pathlib.Path, destination: pathlib.Path
) -> pathlib.Path:
    """Extract regular files/directories below one archive root without links."""
    with tarfile.open(archive, "r:gz") as package:
        members = package.getmembers()
        if not members:
            raise QualificationError("release archive is empty")
        root_names: set[str] = set()
        root_directory_present = False
        for member in members:
            member_path = pathlib.PurePosixPath(member.name)
            if (
                member_path.is_absolute()
                or ".." in member_path.parts
                or not member_path.parts
            ):
                raise QualificationError("release archive contains an unsafe path")
            if not (member.isdir() or member.isfile()):
                raise QualificationError(
                    "release archive contains a link or special file"
                )
            root_names.add(member_path.parts[0])
            if len(member_path.parts) == 1 and member.isdir():
                root_directory_present = True
        if len(root_names) != 1 or not root_directory_present:
            raise QualificationError(
                "release archive members must share exactly one root directory"
            )
        package.extractall(destination, members=members, filter="data")
    root_name = next(iter(root_names))
    return destination / root_name


def read_source_revision(release_root: pathlib.Path) -> str:
    path = release_root / "SOURCE_REVISION"
    try:
        revision = path.read_text(encoding="ascii").strip()
    except OSError as error:
        raise QualificationError(
            f"cannot read packaged SOURCE_REVISION: {error}"
        ) from error
    if not SOURCE_REVISION_PATTERN.fullmatch(revision):
        raise QualificationError("packaged SOURCE_REVISION is not a Git object ID")
    return revision


def read_release_profile(release_root: pathlib.Path) -> str:
    path = release_root / "RELEASE_PROFILE"
    try:
        profile = path.read_text(encoding="ascii").strip()
    except OSError as error:
        raise QualificationError(
            f"cannot read packaged RELEASE_PROFILE: {error}"
        ) from error
    if not RELEASE_PROFILE_PATTERN.fullmatch(profile):
        raise QualificationError("packaged RELEASE_PROFILE is invalid")
    return profile


def read_packaged_worker_version(release_root: pathlib.Path) -> str:
    """Read the version declared by the release packaging step."""
    path = release_root / "VERSION"
    try:
        version = path.read_text(encoding="ascii").strip()
    except OSError as error:
        raise QualificationError(f"cannot read packaged VERSION: {error}") from error
    if not RUNTIME_VERSION_PATTERN.fullmatch(version):
        raise QualificationError("packaged VERSION is invalid")
    return version


def read_qualification_generation(
    release_root: pathlib.Path, profile: str, backend_kind: str
) -> str:
    """Read the backend compatibility generation embedded in the artifact.

    The generation is release policy, not an operator input. Keeping the policy
    in the archive makes a report self-describing and prevents an old hardware
    result from being assigned to a changed backend at promotion time.
    """
    path = release_root / "RELEASE_QUALIFICATION_POLICY.json"
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        generation = document["profiles"][profile]["qualification_generations"][
            backend_kind
        ]["id"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise QualificationError(
            f"cannot read packaged qualification policy: {error}"
        ) from error
    if document.get("schema_version") != POLICY_SCHEMA_VERSION:
        raise QualificationError(
            "packaged qualification policy has unsupported schema"
        )
    if not isinstance(generation, str) or not GENERATION_PATTERN.fullmatch(generation):
        raise QualificationError("packaged backend qualification generation is invalid")
    return generation


def base_client_command(arguments: Arguments, executable: pathlib.Path) -> list[str]:
    return [
        str(executable),
        "--qualification-test-json",
        "--qualification-backend",
        arguments.backend_kind,
    ]


def client_invocations(
    arguments: Arguments, executable: pathlib.Path
) -> list[ClientInvocation]:
    command = base_client_command(arguments, executable)
    if arguments.backend_kind == "cpu":
        invocations = []
        for implementation in ("sse2", "avx2"):
            for threads in (1, arguments.cpu_multi_threads):
                configured = command + [
                    "--qualification-cpu-implementation",
                    implementation,
                    "--cpu-threads",
                    str(threads),
                ]
                invocations.append(
                    ClientInvocation(configured, implementation, threads)
                )
        return invocations
    if arguments.backend_kind in GPU_BACKENDS and arguments.gpu_id is not None:
        command.extend(("--gpu", arguments.gpu_id or ""))
    elif arguments.backend_kind == "fpga":
        command.extend(("--fpga", arguments.fpga or ""))
    return [ClientInvocation(command)]


def integer_field(container: Any, field: str, description: str) -> int:
    if not isinstance(container, dict):
        raise QualificationError(f"client self-test omitted {description}")
    value = container.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise QualificationError(f"client self-test returned invalid {description}")
    return value


def validate_vector(
    vector: Any,
    description: str,
    expected_tested: int,
    expected_found: int | None = None,
    minimum_found: int | None = None,
) -> None:
    tested = integer_field(vector, "candidates_tested", f"{description} tested count")
    found = integer_field(vector, "candidates_found", f"{description} found count")
    if tested != expected_tested:
        raise QualificationError(
            f"{description} tested {tested} candidates; expected {expected_tested}"
        )
    if expected_found is not None and found != expected_found:
        raise QualificationError(
            f"{description} found {found} candidates; expected {expected_found}"
        )
    if minimum_found is not None and found < minimum_found:
        raise QualificationError(
            f"{description} found {found} candidates; expected at least {minimum_found}"
        )


def validate_conformance_evidence(conformance: Any) -> None:
    if not isinstance(conformance, dict):
        raise QualificationError("conformance test omitted evidence")
    smoke = conformance.get("smoke")
    maximum_fibre = conformance.get("maximum_fibre")
    if not isinstance(smoke, dict) or not isinstance(maximum_fibre, dict):
        raise QualificationError(
            "conformance test omitted smoke or maximum-fibre evidence"
        )
    validate_vector(smoke.get("positive"), "smoke positive", 1, expected_found=1)
    validate_vector(smoke.get("negative"), "smoke negative", 1, expected_found=0)
    validate_vector(
        maximum_fibre.get("positive"),
        "maximum-fibre positive",
        MAXIMUM_FIBRE_CANDIDATES,
        minimum_found=1,
    )
    validate_vector(
        maximum_fibre.get("negative"),
        "maximum-fibre negative",
        1,
        expected_found=0,
    )


def validate_self_test_document(
    document: Any, requested_backend: str
) -> dict[str, Any]:
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != SELF_TEST_SCHEMA_VERSION
    ):
        raise QualificationError("client returned an unsupported self-test schema")
    worker_version = document.get("worker_version")
    executors = document.get("executors")
    if not isinstance(worker_version, str) or not worker_version:
        raise QualificationError("client self-test omitted worker_version")
    if not isinstance(executors, list):
        raise QualificationError("client self-test omitted executor records")
    if len(executors) != 1:
        raise QualificationError(
            f"client returned {len(executors)} executor records; expected one selected backend"
        )
    matching = [
        record
        for record in executors
        if isinstance(record, dict) and record.get("backend_kind") == requested_backend
    ]
    if len(matching) != 1:
        raise QualificationError(
            f"client returned {len(matching)} {requested_backend} executor records; expected one"
        )
    record = matching[0]
    if (
        record.get("status") != "pass"
        or record.get("error") is not None
        or record.get("conformance") is None
    ):
        raise QualificationError(f"{requested_backend} conformance test did not pass")
    for field in ("backend_version", "configuration_fingerprint"):
        if not isinstance(record.get(field), str) or not record[field]:
            raise QualificationError(f"client self-test omitted {field}")
    conformance = record["conformance"]
    validate_conformance_evidence(conformance)
    return {
        "worker_version": worker_version,
        "backend_version": record["backend_version"],
        "configuration_fingerprint": record["configuration_fingerprint"],
        "conformance": conformance,
    }


def run_self_test(
    command: Sequence[str], timeout_seconds: int, requested_backend: str
) -> dict[str, Any]:
    environment = os.environ.copy()
    environment.pop("LD_LIBRARY_PATH", None)
    environment.pop("LD_PRELOAD", None)
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        env=environment,
    )
    if completed.returncode != 0:
        if completed.stderr:
            print(completed.stderr.rstrip(), file=sys.stderr)
        raise QualificationError(
            f"packaged client self-test exited with status {completed.returncode}"
        )
    try:
        document = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise QualificationError(
            f"client returned invalid self-test JSON: {error}"
        ) from error
    return validate_self_test_document(document, requested_backend)


def write_report(path: pathlib.Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def make_base_report(arguments: Arguments, digest: str | None) -> dict[str, Any]:
    generated_at = datetime.datetime.now(datetime.timezone.utc)
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": generated_at.replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "status": "fail",
        "qualification_state": "compile-tested",
        "artifact": {
            "sha256": digest,
            "source_revision": None,
            "worker_version": None,
            "profile": None,
        },
        "backend": {
            "kind": arguments.backend_kind,
            "qualification_generation": None,
            "provider_version": None,
            "configuration_class": None,
            "tested_configurations": [],
            # Diagnostic annotation supplied by the operator. Promotion policy
            # must not treat this unverified label as test evidence.
            "runtime_label": arguments.runtime_label,
        },
        "tests": [],
        "failure": None,
    }


def configuration_name(invocation: ClientInvocation) -> str:
    if invocation.cpu_implementation is None:
        return "selected"
    return f"{invocation.cpu_implementation}-threads-{invocation.cpu_threads}"


def configuration_metadata(
    invocation: ClientInvocation, evidence: dict[str, Any]
) -> dict[str, Any]:
    metadata = {
        "name": configuration_name(invocation),
        "provider_version": evidence["backend_version"],
        "configuration_class": evidence["configuration_fingerprint"],
    }
    if invocation.cpu_implementation is not None:
        expected_version = f"cpu-{invocation.cpu_implementation}-bitslice-v1"
        expected_class = f"{expected_version}.threads-{invocation.cpu_threads}"
        if evidence["backend_version"] != expected_version:
            raise QualificationError(
                f"CPU {invocation.cpu_implementation} selection returned "
                f"provider version {evidence['backend_version']}"
            )
        if evidence["configuration_fingerprint"] != expected_class:
            raise QualificationError(
                f"CPU configuration returned {evidence['configuration_fingerprint']}; "
                f"expected {expected_class}"
            )
        metadata["cpu_implementation"] = invocation.cpu_implementation
        metadata["cpu_threads"] = invocation.cpu_threads
    return metadata


def run_invocations(
    invocations: Sequence[ClientInvocation],
    timeout_seconds: int,
    requested_backend: str,
) -> list[tuple[ClientInvocation, dict[str, Any]]]:
    results = []
    for invocation in invocations:
        evidence = run_self_test(invocation.command, timeout_seconds, requested_backend)
        results.append((invocation, evidence))
    return results


def ensure_same_evidence_identity(
    baseline: Sequence[tuple[ClientInvocation, dict[str, Any]]],
    repeated: Sequence[tuple[ClientInvocation, dict[str, Any]]],
) -> None:
    if len(baseline) != len(repeated):
        raise QualificationError("configuration count changed during the bounded soak")
    for (baseline_invocation, baseline_evidence), (
        repeated_invocation,
        repeated_evidence,
    ) in zip(baseline, repeated):
        if baseline_invocation != repeated_invocation:
            raise QualificationError(
                "configuration order changed during the bounded soak"
            )
        if (
            repeated_evidence["worker_version"] != baseline_evidence["worker_version"]
            or repeated_evidence["backend_version"]
            != baseline_evidence["backend_version"]
            or repeated_evidence["configuration_fingerprint"]
            != baseline_evidence["configuration_fingerprint"]
        ):
            raise QualificationError("backend identity changed during the bounded soak")


def qualify(arguments: Arguments) -> int:
    report = make_base_report(arguments, None)
    iterations = 0
    try:
        with tempfile.TemporaryDirectory(
            prefix="keysearcher-qualification-"
        ) as temporary:
            temporary_path = pathlib.Path(temporary)
            # Copy once into a private directory, then hash and execute from that
            # immutable working copy. This prevents a concurrent replacement of
            # the caller's archive from separating tested bytes from the digest.
            private_archive = temporary_path / "release.tar.gz"
            shutil.copyfile(arguments.archive, private_archive)
            report["artifact"]["sha256"] = sha256_file(private_archive)
            extraction_directory = temporary_path / "extracted"
            extraction_directory.mkdir()
            release_root = extract_release_archive(
                private_archive, extraction_directory
            )
            report["artifact"]["source_revision"] = read_source_revision(release_root)
            profile = read_release_profile(release_root)
            report["artifact"]["profile"] = profile
            packaged_worker_version = read_packaged_worker_version(release_root)
            report["backend"]["qualification_generation"] = (
                read_qualification_generation(
                    release_root, profile, arguments.backend_kind
                )
            )
            executable = release_root / "keysearcher-linux-x86_64"
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise QualificationError("packaged worker is absent or not executable")
            invocations = client_invocations(arguments, executable)
            started = time.monotonic()
            first_results = run_invocations(
                invocations,
                arguments.iteration_timeout_seconds,
                arguments.backend_kind,
            )
            iterations = 1
            first_evidence = first_results[0][1]
            if first_evidence["worker_version"] != packaged_worker_version:
                raise QualificationError(
                    "worker self-test version disagrees with packaged VERSION"
                )
            if any(
                evidence["worker_version"] != first_evidence["worker_version"]
                for _, evidence in first_results
            ):
                raise QualificationError(
                    "worker version changed between tested configurations"
                )
            report["artifact"]["worker_version"] = first_evidence["worker_version"]
            tested_configurations = [
                configuration_metadata(invocation, evidence)
                for invocation, evidence in first_results
            ]
            report["backend"]["tested_configurations"] = tested_configurations
            if arguments.backend_kind != "cpu":
                report["backend"]["provider_version"] = first_evidence[
                    "backend_version"
                ]
                report["backend"]["configuration_class"] = first_evidence[
                    "configuration_fingerprint"
                ]
            report["tests"].append(
                {
                    "name": "backend-conformance",
                    "status": "pass",
                    "configurations": [
                        {
                            "name": configuration_name(invocation),
                            "evidence": evidence["conformance"],
                        }
                        for invocation, evidence in first_results
                    ],
                }
            )
            while time.monotonic() - started < arguments.soak_seconds:
                repeated_results = run_invocations(
                    invocations,
                    arguments.iteration_timeout_seconds,
                    arguments.backend_kind,
                )
                ensure_same_evidence_identity(first_results, repeated_results)
                iterations += 1
            elapsed = time.monotonic() - started
            report["tests"].append(
                {
                    "name": "bounded-soak",
                    "status": "pass",
                    "requested_seconds": arguments.soak_seconds,
                    "elapsed_seconds": round(elapsed, 3),
                    "iterations": iterations,
                }
            )
            report["status"] = "pass"
            report["qualification_state"] = "hardware-conformance-tested"
    except (
        OSError,
        UnicodeError,
        subprocess.SubprocessError,
        tarfile.TarError,
        QualificationError,
    ) as error:
        report["failure"] = {
            "category": type(error).__name__,
            "message": "qualification did not complete; see local diagnostics",
        }
        print(f"qualification failed: {error}", file=sys.stderr)
    write_report(arguments.report, report)
    return 0 if report["status"] == "pass" else 1


def main(argv: Sequence[str] | None = None) -> int:
    return qualify(parse_arguments(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
