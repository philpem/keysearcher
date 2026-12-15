#!/usr/bin/env python3
"""Validate hardware evidence before promoting a release candidate.

The packaged artifact selects a repository-owned release profile. The profile,
not workflow input, defines the required backends and soak duration. Successful
validation writes a privacy-bounded aggregate attestation; this script does not
modify GitHub state.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import math
import pathlib
import re
import sys
import tarfile
from typing import Any, Sequence


POLICY_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 1
ATTESTATION_SCHEMA_VERSION = 1
MAXIMUM_FIBRE_CANDIDATES = 1 << 24
MAXIMUM_JSON_BYTES = 1 << 20
MAXIMUM_ARCHIVE_MEMBERS = 4096
TAG_PATTERN = re.compile(r"v[0-9A-Za-z][0-9A-Za-z._-]*\Z")
REVISION_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
PROFILE_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
RUNTIME_LABEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+:-]{0,95}\Z")
FORBIDDEN_REPORT_KEYS = frozenset({
    "uuid",
    "pci_address",
    "serial_number",
    "hostname",
    "username",
    "stable_id",
    "display_name",
    "gpu_id",
    "fpga_path",
    "device_path",
})
CPU_CONFIGURATIONS = {
    "sse2-threads-1": ("sse2", 1),
    "sse2-threads-4": ("sse2", 4),
    "avx2-threads-1": ("avx2", 1),
    "avx2-threads-4": ("avx2", 4),
}


class PromotionError(RuntimeError):
    """Policy, artifact or evidence cannot authorize promotion."""


@dataclasses.dataclass(frozen=True)
class ProfilePolicy:
    name: str
    artifact_name_template: str
    minimum_soak_seconds: int
    required_backend_kinds: tuple[str, ...]
    required_configurations: dict[str, tuple[str, ...]]
    required_backend_identity: dict[str, dict[str, str]]
    required_archive_files: dict[str, str]


@dataclasses.dataclass(frozen=True)
class ArtifactMetadata:
    profile: str
    source_revision: str
    package_root: str


@dataclasses.dataclass(frozen=True)
class Evidence:
    path: pathlib.Path
    document: dict[str, Any]


# Policy and packaged-artifact inputs

def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            block = source.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_json(path: pathlib.Path, description: str) -> dict[str, Any]:
    try:
        if path.stat().st_size > MAXIMUM_JSON_BYTES:
            raise PromotionError(f"{description} {path.name} is too large")
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise PromotionError(
            f"cannot read {description} {path.name}: {error}"
        ) from error
    if not isinstance(document, dict):
        raise PromotionError(f"{description} {path.name} is not a JSON object")
    return document


def require_exact_keys(
    value: Any, expected: set[str], description: str
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PromotionError(f"{description} is not an object")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise PromotionError(
            f"{description} fields differ from schema; "
            f"missing={missing}, extra={extra}"
        )
    return value


def load_policy(path: pathlib.Path, profile_name: str) -> ProfilePolicy:
    """Load the named profile and reject ambiguous or incomplete policy."""
    document = require_exact_keys(
        load_json(path, "release policy"),
        {"schema_version", "profiles"},
        "release policy",
    )
    if document["schema_version"] != POLICY_SCHEMA_VERSION:
        raise PromotionError("release policy has an unsupported schema version")
    profiles = document["profiles"]
    if not isinstance(profiles, dict) or profile_name not in profiles:
        raise PromotionError(f"release profile {profile_name!r} has no policy")
    profile = require_exact_keys(
        profiles[profile_name],
        {
            "artifact_name_template",
            "minimum_soak_seconds",
            "required_backend_kinds",
            "required_configurations",
            "required_backend_identity",
            "required_archive_files",
        },
        f"release profile {profile_name}",
    )
    template = profile["artifact_name_template"]
    minimum_soak = profile["minimum_soak_seconds"]
    required = profile["required_backend_kinds"]
    required_configurations = profile["required_configurations"]
    required_backend_identity = profile["required_backend_identity"]
    required_archive_files = profile["required_archive_files"]
    if not isinstance(template, str) or template.count("{tag}") != 1:
        raise PromotionError(
            "release profile artifact template must contain one {tag}"
        )
    if (
        not isinstance(minimum_soak, int)
        or isinstance(minimum_soak, bool)
        or minimum_soak <= 0
    ):
        raise PromotionError("release profile minimum soak must be positive")
    if (
        not isinstance(required, list)
        or not required
        or any(not isinstance(kind, str) or not kind for kind in required)
        or len(set(required)) != len(required)
    ):
        raise PromotionError(
            "release profile backend kinds must be unique non-empty strings"
        )
    if (
        not isinstance(required_configurations, dict)
        or set(required_configurations) != set(required)
    ):
        raise PromotionError(
            "release profile must define configurations for every backend"
        )
    normalized_configurations = {}
    for kind in required:
        names = required_configurations[kind]
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise PromotionError(
                f"release profile configurations for {kind} must be unique strings"
            )
        normalized_configurations[kind] = tuple(names)
    if (
        not isinstance(required_backend_identity, dict)
        or not set(required_backend_identity).issubset(set(required))
    ):
        raise PromotionError(
            "release profile backend identities must name required backends"
        )
    normalized_identities = {}
    for kind, identity_value in required_backend_identity.items():
        identity = require_exact_keys(
            identity_value,
            {"provider_version", "configuration_class"},
            f"release profile identity for {kind}",
        )
        if any(not isinstance(value, str) or not value for value in identity.values()):
            raise PromotionError(
                f"release profile identity for {kind} must contain strings"
            )
        normalized_identities[kind] = dict(identity)
    if not isinstance(required_archive_files, dict):
        raise PromotionError("release profile archive files must be an object")
    normalized_archive_files = {}
    for relative_name, digest in required_archive_files.items():
        if not isinstance(relative_name, str):
            raise PromotionError("release profile contains an invalid archive file")
        relative_path = pathlib.PurePosixPath(relative_name)
        if (
            not relative_name
            or relative_path.is_absolute()
            or ".." in relative_path.parts
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise PromotionError("release profile contains an invalid archive file")
        normalized_archive_files[relative_name] = digest
    return ProfilePolicy(
        profile_name,
        template,
        minimum_soak,
        tuple(required),
        normalized_configurations,
        normalized_identities,
        normalized_archive_files,
    )


def read_small_archive_member(
    package: tarfile.TarFile, member: tarfile.TarInfo, description: str
) -> str:
    member_path = pathlib.PurePosixPath(member.name)
    if (
        member_path.is_absolute()
        or ".." in member_path.parts
        or len(member_path.parts) != 2
        or not member.isfile()
        or member.size > 128
    ):
        raise PromotionError(f"packaged {description} has an invalid entry")
    source = package.extractfile(member)
    if source is None:
        raise PromotionError(f"cannot read packaged {description}")
    try:
        return source.read().decode("ascii").strip()
    except UnicodeError as error:
        raise PromotionError(f"packaged {description} is not ASCII") from error


def read_artifact_metadata(archive: pathlib.Path) -> ArtifactMetadata:
    """Read profile and revision from a safe, single-root release archive."""
    try:
        with tarfile.open(archive, "r:gz") as package:
            members = package.getmembers()
            if len(members) > MAXIMUM_ARCHIVE_MEMBERS:
                raise PromotionError("release archive contains too many entries")
            roots: set[str] = set()
            for member in members:
                member_path = pathlib.PurePosixPath(member.name)
                if (
                    member_path.is_absolute()
                    or ".." in member_path.parts
                    or not member_path.parts
                    or not (member.isdir() or member.isfile())
                ):
                    raise PromotionError("release archive contains an unsafe entry")
                roots.add(member_path.parts[0])
            if len(roots) != 1:
                raise PromotionError("release archive does not have one package root")
            profile_members = [
                member
                for member in members
                if pathlib.PurePosixPath(member.name).name == "RELEASE_PROFILE"
            ]
            revision_members = [
                member
                for member in members
                if pathlib.PurePosixPath(member.name).name == "SOURCE_REVISION"
            ]
            if len(profile_members) != 1 or len(revision_members) != 1:
                raise PromotionError(
                    "archive must contain one RELEASE_PROFILE and SOURCE_REVISION"
                )
            profile_member = profile_members[0]
            revision_member = revision_members[0]
            if (
                pathlib.PurePosixPath(profile_member.name).parent
                != pathlib.PurePosixPath(revision_member.name).parent
            ):
                raise PromotionError("packaged metadata has different roots")
            profile = read_small_archive_member(
                package, profile_member, "RELEASE_PROFILE"
            )
            revision = read_small_archive_member(
                package, revision_member, "SOURCE_REVISION"
            )
    except (OSError, tarfile.TarError) as error:
        raise PromotionError(f"cannot inspect release archive: {error}") from error
    if not PROFILE_PATTERN.fullmatch(profile):
        raise PromotionError("packaged release profile is invalid")
    if not REVISION_PATTERN.fullmatch(revision):
        raise PromotionError("packaged source revision is invalid")
    return ArtifactMetadata(profile, revision, next(iter(roots)))


def validate_required_archive_files(
    archive: pathlib.Path,
    artifact: ArtifactMetadata,
    required_files: dict[str, str],
) -> None:
    """Require exact profile-selected files inside the candidate archive.

    FPGA programming images are an exclusive set, not merely required files.
    An extra historical image would leave deployment operators with an
    ambiguous choice even when the qualified production image is present.
    """
    try:
        with tarfile.open(archive, "r:gz") as package:
            members_by_name: dict[str, list[tarfile.TarInfo]] = {}
            for member in package.getmembers():
                members_by_name.setdefault(member.name, []).append(member)
            for relative_name, expected_digest in required_files.items():
                member_name = f"{artifact.package_root}/{relative_name}"
                members = members_by_name.get(member_name, [])
                if len(members) != 1 or not members[0].isfile():
                    raise PromotionError(
                        f"release archive must contain one regular {relative_name}"
                    )
                source = package.extractfile(members[0])
                if source is None:
                    raise PromotionError(
                        f"cannot read required archive file {relative_name}"
                    )
                digest = hashlib.sha256()
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    digest.update(block)
                if digest.hexdigest() != expected_digest:
                    raise PromotionError(
                        f"required archive file {relative_name} has the wrong digest"
                    )

            expected_bitfiles = {
                name
                for name in required_files
                if pathlib.PurePosixPath(name).parts[:2]
                == ("fpga", "bitstreams")
                and pathlib.PurePosixPath(name).suffix == ".bit"
            }
            packaged_bitfiles = set()
            for member in package.getmembers():
                member_path = pathlib.PurePosixPath(member.name)
                try:
                    relative_path = member_path.relative_to(artifact.package_root)
                except ValueError:
                    continue
                if (
                    relative_path.parts[:2] == ("fpga", "bitstreams")
                    and relative_path.suffix == ".bit"
                ):
                    packaged_bitfiles.add(str(relative_path))
            if packaged_bitfiles != expected_bitfiles:
                raise PromotionError(
                    "release archive FPGA bitfiles differ from policy"
                )
    except (OSError, tarfile.TarError) as error:
        raise PromotionError(f"cannot inspect required archive files: {error}") from error


# Qualification report schema and policy checks

def reject_forbidden_keys(value: Any, path: str = "report") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_REPORT_KEYS:
                raise PromotionError(
                    f"{path} contains forbidden identity field {key}"
                )
            reject_forbidden_keys(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_forbidden_keys(child, f"{path}[{index}]")


def nonnegative_integer(value: Any, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PromotionError(f"{description} must be a non-negative integer")
    return value


def validate_vector(
    value: Any,
    description: str,
    expected_tested: int,
    expected_found: int | None = None,
    minimum_found: int | None = None,
) -> None:
    vector = require_exact_keys(
        value, {"candidates_tested", "candidates_found"}, description
    )
    tested = nonnegative_integer(
        vector["candidates_tested"], f"{description} candidates_tested"
    )
    found = nonnegative_integer(
        vector["candidates_found"], f"{description} candidates_found"
    )
    if tested != expected_tested:
        raise PromotionError(
            f"{description} tested {tested}; expected {expected_tested}"
        )
    if expected_found is not None and found != expected_found:
        raise PromotionError(
            f"{description} found {found}; expected {expected_found}"
        )
    if minimum_found is not None and found < minimum_found:
        raise PromotionError(
            f"{description} found {found}; expected at least {minimum_found}"
        )


def validate_conformance(value: Any, description: str) -> None:
    """Validate the immutable smoke and maximum-fibre evidence vectors."""
    conformance = require_exact_keys(
        value, {"smoke", "maximum_fibre"}, description
    )
    smoke = require_exact_keys(
        conformance["smoke"], {"positive", "negative"}, f"{description} smoke"
    )
    maximum = require_exact_keys(
        conformance["maximum_fibre"],
        {"positive", "negative"},
        f"{description} maximum_fibre",
    )
    validate_vector(smoke["positive"], f"{description} smoke positive", 1, 1)
    validate_vector(smoke["negative"], f"{description} smoke negative", 1, 0)
    validate_vector(
        maximum["positive"],
        f"{description} maximum positive",
        MAXIMUM_FIBRE_CANDIDATES,
        minimum_found=1,
    )
    validate_vector(
        maximum["negative"], f"{description} maximum negative", 1, 0
    )


def validate_cpu_configurations(
    metadata: Any,
    conformance: Any,
    required_names: Sequence[str],
    report_name: str,
) -> None:
    """Require the core profile's complete SSE2 and AVX2 thread matrix."""
    if not isinstance(metadata, list) or not isinstance(conformance, list):
        raise PromotionError(f"CPU report {report_name} omits configuration arrays")
    metadata_by_name = {
        record.get("name"): record for record in metadata if isinstance(record, dict)
    }
    conformance_by_name = {
        record.get("name"): record
        for record in conformance
        if isinstance(record, dict)
    }
    expected_names = set(required_names)
    if expected_names != set(CPU_CONFIGURATIONS):
        raise PromotionError("core CPU policy does not name the supported matrix")
    if (
        len(metadata_by_name) != len(metadata)
        or len(conformance_by_name) != len(conformance)
        or set(metadata_by_name) != expected_names
        or set(conformance_by_name) != expected_names
    ):
        raise PromotionError(
            f"CPU report {report_name} does not contain the required SSE2/AVX2 matrix"
        )
    for name, (implementation, threads) in CPU_CONFIGURATIONS.items():
        expected_version = f"cpu-{implementation}-bitslice-v1"
        expected_class = f"{expected_version}.threads-{threads}"
        record = require_exact_keys(
            metadata_by_name[name],
            {
                "name", "provider_version", "configuration_class",
                "cpu_implementation", "cpu_threads",
            },
            f"CPU configuration {name}",
        )
        if (
            record["cpu_implementation"] != implementation
            or record["cpu_threads"] != threads
            or record["provider_version"] != expected_version
            or record["configuration_class"] != expected_class
        ):
            raise PromotionError(f"CPU configuration {name} has inconsistent identity")
        test = require_exact_keys(
            conformance_by_name[name], {"name", "evidence"},
            f"CPU conformance {name}",
        )
        validate_conformance(test["evidence"], f"CPU conformance {name}")


def validate_single_configuration(
    metadata: Any,
    conformance: Any,
    backend: dict[str, Any],
    required_names: Sequence[str],
    report_name: str,
) -> None:
    """Validate one explicitly selected accelerator configuration."""
    if list(required_names) != ["selected"]:
        raise PromotionError(
            f"release policy for {backend['kind']} must require selected"
        )
    if not isinstance(metadata, list) or len(metadata) != 1:
        raise PromotionError(f"report {report_name} must contain one configuration")
    if not isinstance(conformance, list) or len(conformance) != 1:
        raise PromotionError(f"report {report_name} must contain one conformance result")
    metadata_record = require_exact_keys(
        metadata[0], {"name", "provider_version", "configuration_class"},
        f"report {report_name} configuration",
    )
    if (
        metadata_record["name"] != "selected"
        or metadata_record["provider_version"] != backend["provider_version"]
        or metadata_record["configuration_class"] != backend["configuration_class"]
    ):
        raise PromotionError(f"report {report_name} configuration identity disagrees")
    test = require_exact_keys(
        conformance[0], {"name", "evidence"},
        f"report {report_name} conformance",
    )
    if test["name"] != "selected":
        raise PromotionError(f"report {report_name} conformance name is invalid")
    validate_conformance(test["evidence"], f"report {report_name} conformance")


def named_tests(value: Any, report_name: str) -> dict[str, dict[str, Any]]:
    if not isinstance(value, list):
        raise PromotionError(f"report {report_name} tests is not an array")
    tests = {
        test.get("name"): test for test in value if isinstance(test, dict)
    }
    if len(tests) != len(value) or set(tests) != {"backend-conformance", "bounded-soak"}:
        raise PromotionError(
            f"report {report_name} must contain one conformance and one soak test"
        )
    return tests


def validate_report(
    path: pathlib.Path,
    artifact_digest: str,
    artifact: ArtifactMetadata,
    policy: ProfilePolicy,
) -> Evidence:
    """Validate one backend report against the artifact and profile policy."""
    document = require_exact_keys(
        load_json(path, "qualification report"),
        {
            "schema_version", "generated_at", "status", "qualification_state",
            "artifact", "backend", "tests", "failure",
        },
        f"qualification report {path.name}",
    )
    reject_forbidden_keys(document)
    if document["schema_version"] != REPORT_SCHEMA_VERSION:
        raise PromotionError(f"report {path.name} has unsupported schema")
    if not isinstance(document["generated_at"], str) or not document["generated_at"]:
        raise PromotionError(f"report {path.name} omits generated_at")
    if document["status"] != "pass" or document["failure"] is not None:
        raise PromotionError(f"report {path.name} did not pass")
    if document["qualification_state"] != "hardware-conformance-tested":
        raise PromotionError(f"report {path.name} has the wrong qualification state")

    artifact_record = require_exact_keys(
        document["artifact"],
        {"sha256", "source_revision", "worker_version", "profile"},
        f"report {path.name} artifact",
    )
    if artifact_record["sha256"] != artifact_digest:
        raise PromotionError(f"report {path.name} has the wrong artifact digest")
    if artifact_record["source_revision"] != artifact.source_revision:
        raise PromotionError(f"report {path.name} has the wrong source revision")
    if artifact_record["profile"] != artifact.profile:
        raise PromotionError(f"report {path.name} has the wrong release profile")
    if (
        not isinstance(artifact_record["worker_version"], str)
        or not artifact_record["worker_version"]
    ):
        raise PromotionError(f"report {path.name} omits worker version")

    backend = require_exact_keys(
        document["backend"],
        {
            "kind", "provider_version", "configuration_class",
            "tested_configurations", "runtime_label",
        },
        f"report {path.name} backend",
    )
    kind = backend["kind"]
    if kind not in policy.required_backend_kinds:
        raise PromotionError(f"report {path.name} has unexpected backend {kind!r}")
    if (
        not isinstance(backend["runtime_label"], str)
        or not RUNTIME_LABEL_PATTERN.fullmatch(backend["runtime_label"])
    ):
        raise PromotionError(f"report {path.name} has invalid runtime label")
    tests = named_tests(document["tests"], path.name)
    conformance = require_exact_keys(
        tests["backend-conformance"],
        {"name", "status", "configurations"},
        f"report {path.name} backend-conformance",
    )
    if conformance["status"] != "pass":
        raise PromotionError(f"report {path.name} conformance did not pass")
    if kind == "cpu":
        if backend["provider_version"] is not None or backend["configuration_class"] is not None:
            raise PromotionError(f"CPU report {path.name} has ambiguous top-level identity")
        validate_cpu_configurations(
            backend["tested_configurations"],
            conformance["configurations"],
            policy.required_configurations[kind],
            path.name,
        )
    else:
        if (
            not isinstance(backend["provider_version"], str)
            or not backend["provider_version"]
            or not isinstance(backend["configuration_class"], str)
            or not backend["configuration_class"]
        ):
            raise PromotionError(f"report {path.name} omits backend identity")
        validate_single_configuration(
            backend["tested_configurations"], conformance["configurations"],
            backend, policy.required_configurations[kind], path.name,
        )
    required_identity = policy.required_backend_identity.get(kind)
    if required_identity is not None and (
        backend["provider_version"] != required_identity["provider_version"]
        or backend["configuration_class"]
        != required_identity["configuration_class"]
    ):
        raise PromotionError(
            f"report {path.name} does not match the required {kind} identity"
        )

    soak = require_exact_keys(
        tests["bounded-soak"],
        {"name", "status", "requested_seconds", "elapsed_seconds", "iterations"},
        f"report {path.name} bounded-soak",
    )
    requested = soak["requested_seconds"]
    elapsed = soak["elapsed_seconds"]
    iterations = soak["iterations"]
    if soak["status"] != "pass":
        raise PromotionError(f"report {path.name} soak did not pass")
    if (
        not isinstance(requested, int)
        or isinstance(requested, bool)
        or requested < policy.minimum_soak_seconds
    ):
        raise PromotionError(f"report {path.name} soak is too short")
    if (
        not isinstance(elapsed, (int, float))
        or isinstance(elapsed, bool)
        or not math.isfinite(elapsed)
        or elapsed < requested
    ):
        raise PromotionError(f"report {path.name} elapsed soak is too short")
    if (
        not isinstance(iterations, int)
        or isinstance(iterations, bool)
        or iterations < 1
    ):
        raise PromotionError(f"report {path.name} has invalid soak iterations")
    return Evidence(path, document)


# Complete evidence set and aggregate release attestation

def validate_evidence_set(
    policy_path: pathlib.Path,
    archive: pathlib.Path,
    tag: str,
    expected_revision: str,
    report_paths: Sequence[pathlib.Path],
) -> tuple[ProfilePolicy, ArtifactMetadata, str, list[Evidence]]:
    """Validate one complete, artifact-bound set of backend evidence."""
    if not TAG_PATTERN.fullmatch(tag):
        raise PromotionError("release tag is invalid")
    if not REVISION_PATTERN.fullmatch(expected_revision):
        raise PromotionError("expected source revision is invalid")
    artifact = read_artifact_metadata(archive)
    if artifact.source_revision != expected_revision:
        raise PromotionError("packaged source revision does not match release tag")
    policy = load_policy(policy_path, artifact.profile)
    validate_required_archive_files(
        archive, artifact, policy.required_archive_files
    )
    expected_name = policy.artifact_name_template.format(tag=tag)
    if archive.name != expected_name:
        raise PromotionError(
            f"release artifact is named {archive.name!r}; expected {expected_name!r}"
        )
    digest = sha256_file(archive)
    evidence = [
        validate_report(path, digest, artifact, policy) for path in report_paths
    ]
    kinds = [item.document["backend"]["kind"] for item in evidence]
    duplicates = sorted(kind for kind in set(kinds) if kinds.count(kind) > 1)
    if duplicates:
        raise PromotionError(f"duplicate qualification reports for {duplicates}")
    missing = sorted(set(policy.required_backend_kinds) - set(kinds))
    if missing:
        raise PromotionError(f"missing qualification reports for {missing}")
    versions = {item.document["artifact"]["worker_version"] for item in evidence}
    if len(versions) != 1:
        raise PromotionError("qualification reports disagree on worker version")
    return policy, artifact, digest, evidence


def evidence_backend_kind(evidence: Evidence) -> str:
    """Return the validated backend kind used to order aggregate evidence."""
    return evidence.document["backend"]["kind"]


def build_attestation(
    policy: ProfilePolicy,
    artifact: ArtifactMetadata,
    artifact_name: str,
    artifact_digest: str,
    tag: str,
    evidence: Sequence[Evidence],
) -> dict[str, Any]:
    """Create the aggregate release-qualified record from validated reports."""
    generated_at = datetime.datetime.now(datetime.timezone.utc)
    worker_version = evidence[0].document["artifact"]["worker_version"]
    reports = []
    for item in sorted(evidence, key=evidence_backend_kind):
        backend = item.document["backend"]
        tests = named_tests(item.document["tests"], item.path.name)
        reports.append({
            "backend_kind": backend["kind"],
            "runtime_label": backend["runtime_label"],
            "tested_configurations": backend["tested_configurations"],
            "soak_seconds": tests["bounded-soak"]["requested_seconds"],
            "report_sha256": sha256_file(item.path),
        })
    return {
        "schema_version": ATTESTATION_SCHEMA_VERSION,
        "generated_at": generated_at.replace(microsecond=0).isoformat().replace(
            "+00:00", "Z"
        ),
        "status": "pass",
        "qualification_state": "release-qualified",
        "release": {
            "tag": tag,
            "profile": policy.name,
            "artifact_name": artifact_name,
            "artifact_sha256": artifact_digest,
            "source_revision": artifact.source_revision,
            "worker_version": worker_version,
        },
        "required_backend_kinds": list(policy.required_backend_kinds),
        "required_configurations": {
            kind: list(names)
            for kind, names in policy.required_configurations.items()
        },
        "required_backend_identity": policy.required_backend_identity,
        "required_archive_files": policy.required_archive_files,
        "reports": reports,
    }


def validate_attestation_binding(
    attestation_path: pathlib.Path,
    archive: pathlib.Path,
    tag: str,
) -> None:
    """Confirm that a staged aggregate still names the downloaded candidate."""
    if not TAG_PATTERN.fullmatch(tag):
        raise PromotionError("release tag is invalid")
    attestation = require_exact_keys(
        load_json(attestation_path, "release attestation"),
        {
            "schema_version",
            "generated_at",
            "status",
            "qualification_state",
            "release",
            "required_backend_kinds",
            "required_configurations",
            "required_backend_identity",
            "required_archive_files",
            "reports",
        },
        "release attestation",
    )
    if (
        attestation["schema_version"] != ATTESTATION_SCHEMA_VERSION
        or attestation["status"] != "pass"
        or attestation["qualification_state"] != "release-qualified"
    ):
        raise PromotionError("release attestation is not release-qualified")
    release = require_exact_keys(
        attestation["release"],
        {
            "tag",
            "profile",
            "artifact_name",
            "artifact_sha256",
            "source_revision",
            "worker_version",
        },
        "release attestation artifact",
    )
    artifact = read_artifact_metadata(archive)
    if release["tag"] != tag:
        raise PromotionError("release attestation has the wrong tag")
    if release["artifact_name"] != archive.name:
        raise PromotionError("release attestation has the wrong artifact name")
    if release["artifact_sha256"] != sha256_file(archive):
        raise PromotionError("release attestation has the wrong artifact digest")
    if (
        release["profile"] != artifact.profile
        or release["source_revision"] != artifact.source_revision
    ):
        raise PromotionError("release attestation has the wrong artifact metadata")


# Command-line orchestration

def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="validate release-candidate hardware evidence"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    aggregate = commands.add_parser(
        "aggregate", help="validate backend reports and write an attestation"
    )
    aggregate.add_argument("--policy", required=True, type=pathlib.Path)
    aggregate.add_argument("--archive", required=True, type=pathlib.Path)
    aggregate.add_argument("--tag", required=True)
    aggregate.add_argument("--source-revision", required=True)
    aggregate.add_argument("--output", required=True, type=pathlib.Path)
    aggregate.add_argument("reports", nargs="+", type=pathlib.Path)
    verify = commands.add_parser(
        "verify-binding", help="recheck an attestation against an archive"
    )
    verify.add_argument("--archive", required=True, type=pathlib.Path)
    verify.add_argument("--tag", required=True)
    verify.add_argument("attestation", type=pathlib.Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        if arguments.command == "verify-binding":
            validate_attestation_binding(
                arguments.attestation, arguments.archive, arguments.tag
            )
            return 0
        policy, artifact, digest, evidence = validate_evidence_set(
            arguments.policy,
            arguments.archive,
            arguments.tag,
            arguments.source_revision,
            arguments.reports,
        )
        attestation = build_attestation(
            policy,
            artifact,
            arguments.archive.name,
            digest,
            arguments.tag,
            evidence,
        )
        arguments.output.write_text(
            json.dumps(attestation, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except (OSError, PromotionError) as error:
        print(f"release promotion rejected: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
