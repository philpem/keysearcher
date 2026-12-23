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
import functools
import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
import tarfile
from typing import Any, Callable, Sequence


POLICY_SCHEMA_VERSION = 2
REPORT_SCHEMA_VERSION = 2
LEGACY_REPORT_SCHEMA_VERSION = 1
ATTESTATION_SCHEMA_VERSION = 2
MAXIMUM_FIBRE_CANDIDATES = 1 << 24
MAXIMUM_JSON_BYTES = 1 << 20
MAXIMUM_ARCHIVE_MEMBERS = 4096
TAG_PATTERN = re.compile(r"v[0-9A-Za-z][0-9A-Za-z._-]*\Z")
REVISION_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
PROFILE_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
GENERATION_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,95}\Z")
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
    qualification_generations: dict[str, "QualificationGeneration"]
    required_configurations: dict[str, tuple[str, ...]]
    required_backend_identity: dict[str, dict[str, str]]
    required_archive_files: dict[str, str]


@dataclasses.dataclass(frozen=True)
class ArtifactMetadata:
    profile: str
    source_revision: str
    worker_version: str
    package_root: str
    policy_sha256: str


@dataclasses.dataclass(frozen=True)
class QualificationGeneration:
    identifier: str
    legacy_sources: dict[str, str]


@dataclasses.dataclass(frozen=True)
class Evidence:
    path: pathlib.Path
    document: dict[str, Any]
    basis: str
    qualification_generation: str
    source_release_tag: str | None = None


@dataclasses.dataclass(frozen=True)
class InheritedReport:
    source_release_tag: str
    path: pathlib.Path


TagRevisionResolver = Callable[[str], str]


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


def resolve_tag_revision(tag: str, repository_path: pathlib.Path) -> str:
    """Resolve an exact local tag ref to the commit it identifies.

    Short ref names are deliberately excluded: a branch with the same name as
    a release tag must never become qualification lineage by ref ambiguity.
    """
    if not TAG_PATTERN.fullmatch(tag):
        raise PromotionError(f"release tag {tag!r} is invalid")
    try:
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(repository_path),
                "rev-parse",
                "--verify",
                f"refs/tags/{tag}^{{commit}}",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise PromotionError(f"cannot resolve release tag {tag!r}: {error}") from error
    revision = completed.stdout.strip()
    if completed.returncode != 0 or not REVISION_PATTERN.fullmatch(revision):
        raise PromotionError(f"cannot resolve release tag {tag!r} to a commit")
    return revision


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
            "qualification_generations",
            "required_configurations",
            "required_backend_identity",
            "required_archive_files",
        },
        f"release profile {profile_name}",
    )
    template = profile["artifact_name_template"]
    minimum_soak = profile["minimum_soak_seconds"]
    required = profile["required_backend_kinds"]
    qualification_generations = profile["qualification_generations"]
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
        not isinstance(qualification_generations, dict)
        or not set(required).issubset(qualification_generations)
    ):
        raise PromotionError(
            "release profile must define a generation for every backend"
        )
    normalized_generations = {}
    for kind in qualification_generations:
        if not isinstance(kind, str) or not kind:
            raise PromotionError("release profile has an invalid backend generation")
        generation = require_exact_keys(
            qualification_generations[kind],
            {"id", "legacy_sources"},
            f"release profile qualification generation for {kind}",
        )
        identifier = generation["id"]
        legacy_sources = generation["legacy_sources"]
        if (
            not isinstance(identifier, str)
            or not GENERATION_PATTERN.fullmatch(identifier)
            or not isinstance(legacy_sources, dict)
            or any(
                not isinstance(tag, str)
                or not TAG_PATTERN.fullmatch(tag)
                or not isinstance(revision, str)
                or not REVISION_PATTERN.fullmatch(revision)
                for tag, revision in legacy_sources.items()
            )
        ):
            raise PromotionError(
                f"release profile qualification generation for {kind} is invalid"
            )
        normalized_generations[kind] = QualificationGeneration(
            identifier, dict(legacy_sources)
        )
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
        normalized_generations,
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
    """Read release identity and embedded policy from a safe archive."""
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
            version_members = [
                member
                for member in members
                if pathlib.PurePosixPath(member.name).name == "VERSION"
            ]
            policy_members = [
                member
                for member in members
                if pathlib.PurePosixPath(member.name).name
                == "RELEASE_QUALIFICATION_POLICY.json"
            ]
            if any(
                len(selected) != 1
                for selected in (
                    profile_members,
                    revision_members,
                    version_members,
                    policy_members,
                )
            ):
                raise PromotionError(
                    "archive must contain one profile, revision, version and policy"
                )
            profile_member = profile_members[0]
            revision_member = revision_members[0]
            version_member = version_members[0]
            policy_member = policy_members[0]
            metadata_parents = {
                pathlib.PurePosixPath(member.name).parent
                for member in (
                    profile_member,
                    revision_member,
                    version_member,
                    policy_member,
                )
            }
            if len(metadata_parents) != 1:
                raise PromotionError("packaged metadata has different roots")
            profile = read_small_archive_member(
                package, profile_member, "RELEASE_PROFILE"
            )
            revision = read_small_archive_member(
                package, revision_member, "SOURCE_REVISION"
            )
            worker_version = read_small_archive_member(
                package, version_member, "VERSION"
            )
            if not policy_member.isfile() or policy_member.size > MAXIMUM_JSON_BYTES:
                raise PromotionError("packaged release policy has an invalid entry")
            policy_source = package.extractfile(policy_member)
            if policy_source is None:
                raise PromotionError("cannot read packaged release policy")
            policy_sha256 = hashlib.sha256(policy_source.read()).hexdigest()
    except (OSError, tarfile.TarError) as error:
        raise PromotionError(f"cannot inspect release archive: {error}") from error
    if not PROFILE_PATTERN.fullmatch(profile):
        raise PromotionError("packaged release profile is invalid")
    if not REVISION_PATTERN.fullmatch(revision):
        raise PromotionError("packaged source revision is invalid")
    if not RUNTIME_LABEL_PATTERN.fullmatch(worker_version):
        raise PromotionError("packaged worker version is invalid")
    return ArtifactMetadata(
        profile,
        revision,
        worker_version,
        next(iter(roots)),
        policy_sha256,
    )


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


def validate_report_artifact(
    value: Any,
    report_name: str,
    basis: str,
    artifact_digest: str,
    current_artifact: ArtifactMetadata,
) -> dict[str, Any]:
    """Validate a report's source artifact and any current-artifact binding."""
    artifact = require_exact_keys(
        value,
        {"sha256", "source_revision", "worker_version", "profile"},
        f"report {report_name} artifact",
    )
    if (
        not isinstance(artifact["sha256"], str)
        or not re.fullmatch(r"[0-9a-f]{64}", artifact["sha256"])
        or not isinstance(artifact["source_revision"], str)
        or not REVISION_PATTERN.fullmatch(artifact["source_revision"])
        or not isinstance(artifact["worker_version"], str)
        or not RUNTIME_LABEL_PATTERN.fullmatch(artifact["worker_version"])
    ):
        raise PromotionError(f"report {report_name} has invalid artifact identity")
    if artifact["profile"] != current_artifact.profile:
        raise PromotionError(f"report {report_name} has the wrong release profile")
    if basis == "fresh":
        if artifact["sha256"] != artifact_digest:
            raise PromotionError(f"report {report_name} has the wrong artifact digest")
        if artifact["source_revision"] != current_artifact.source_revision:
            raise PromotionError(f"report {report_name} has the wrong source revision")
        if artifact["worker_version"] != current_artifact.worker_version:
            raise PromotionError(f"report {report_name} has the wrong worker version")
    return artifact


def validate_report_generation(
    backend: dict[str, Any],
    schema_version: int,
    artifact: dict[str, Any],
    policy: ProfilePolicy,
    report_name: str,
    source_release_tag: str | None,
) -> str:
    """Resolve a report generation, including the bounded schema-v1 bridge."""
    kind = backend["kind"]
    generation_policy = policy.qualification_generations[kind]
    if schema_version == REPORT_SCHEMA_VERSION:
        generation = backend["qualification_generation"]
        if generation != generation_policy.identifier:
            raise PromotionError(
                f"report {report_name} has the wrong {kind} qualification generation"
            )
        return generation
    if (
        source_release_tag is None
        or generation_policy.legacy_sources.get(source_release_tag)
        != artifact["source_revision"]
    ):
        raise PromotionError(
            f"legacy report {report_name} is not approved for the {kind} generation"
        )
    return generation_policy.identifier


def validate_report(
    path: pathlib.Path,
    artifact_digest: str,
    artifact: ArtifactMetadata,
    policy: ProfilePolicy,
    basis: str = "fresh",
    source_release_tag: str | None = None,
    source_tag_revision: str | None = None,
) -> Evidence:
    """Validate fresh or explicitly inherited backend hardware evidence."""
    raw_document = load_json(path, "qualification report")
    document = require_exact_keys(
        raw_document,
        {
            "schema_version", "generated_at", "status", "qualification_state",
            "artifact", "backend", "tests", "failure",
        },
        f"qualification report {path.name}",
    )
    reject_forbidden_keys(document)
    schema_version = document["schema_version"]
    if schema_version not in (LEGACY_REPORT_SCHEMA_VERSION, REPORT_SCHEMA_VERSION):
        raise PromotionError(f"report {path.name} has unsupported schema")
    if basis not in ("fresh", "inherited"):
        raise PromotionError(f"report {path.name} has invalid evidence basis")
    if basis == "fresh" and schema_version != REPORT_SCHEMA_VERSION:
        raise PromotionError(f"fresh report {path.name} uses a legacy schema")
    if basis == "inherited" and (
        source_release_tag is None or not TAG_PATTERN.fullmatch(source_release_tag)
    ):
        raise PromotionError(f"report {path.name} has an invalid source release tag")
    if not isinstance(document["generated_at"], str) or not document["generated_at"]:
        raise PromotionError(f"report {path.name} omits generated_at")
    if document["status"] != "pass" or document["failure"] is not None:
        raise PromotionError(f"report {path.name} did not pass")
    if document["qualification_state"] != "hardware-conformance-tested":
        raise PromotionError(f"report {path.name} has the wrong qualification state")

    artifact_record = validate_report_artifact(
        document["artifact"], path.name, basis, artifact_digest, artifact
    )
    if (
        basis == "inherited"
        and artifact_record["source_revision"] != source_tag_revision
    ):
        raise PromotionError(
            f"report {path.name} source revision does not match "
            f"release tag {source_release_tag!r}"
        )

    backend_fields = {
        "kind", "provider_version", "configuration_class",
        "tested_configurations", "runtime_label",
    }
    if schema_version == REPORT_SCHEMA_VERSION:
        backend_fields.add("qualification_generation")
    backend = require_exact_keys(
        document["backend"],
        backend_fields,
        f"report {path.name} backend",
    )
    kind = backend["kind"]
    if kind not in policy.required_backend_kinds:
        raise PromotionError(f"report {path.name} has unexpected backend {kind!r}")
    qualification_generation = validate_report_generation(
        backend,
        schema_version,
        artifact_record,
        policy,
        path.name,
        source_release_tag,
    )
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
    return Evidence(
        path,
        document,
        basis,
        qualification_generation,
        source_release_tag,
    )


# Complete evidence set and aggregate release attestation

def validate_evidence_set(
    policy_path: pathlib.Path,
    archive: pathlib.Path,
    tag: str,
    expected_revision: str,
    report_paths: Sequence[pathlib.Path],
    inherited_reports: Sequence[InheritedReport] = (),
    tag_revision_resolver: TagRevisionResolver | None = None,
) -> tuple[ProfilePolicy, ArtifactMetadata, str, list[Evidence]]:
    """Validate current packaging plus a complete backend evidence lineage."""
    if not TAG_PATTERN.fullmatch(tag):
        raise PromotionError("release tag is invalid")
    if not REVISION_PATTERN.fullmatch(expected_revision):
        raise PromotionError("expected source revision is invalid")
    artifact = read_artifact_metadata(archive)
    if artifact.source_revision != expected_revision:
        raise PromotionError("packaged source revision does not match release tag")
    policy = load_policy(policy_path, artifact.profile)
    if artifact.policy_sha256 != sha256_file(policy_path):
        raise PromotionError("packaged release policy differs from promotion policy")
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
    if tag_revision_resolver is None:
        tag_revision_resolver = functools.partial(
            resolve_tag_revision, repository_path=policy_path.parent
        )
    for inherited in inherited_reports:
        evidence.append(
            validate_report(
                inherited.path,
                digest,
                artifact,
                policy,
                basis="inherited",
                source_release_tag=inherited.source_release_tag,
                source_tag_revision=tag_revision_resolver(
                    inherited.source_release_tag
                ),
            )
        )
    kinds = [item.document["backend"]["kind"] for item in evidence]
    duplicates = sorted(kind for kind in set(kinds) if kinds.count(kind) > 1)
    if duplicates:
        raise PromotionError(f"duplicate qualification reports for {duplicates}")
    missing = sorted(set(policy.required_backend_kinds) - set(kinds))
    if missing:
        raise PromotionError(f"missing qualification reports for {missing}")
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
    reports = []
    for item in sorted(evidence, key=evidence_backend_kind):
        backend = item.document["backend"]
        tests = named_tests(item.document["tests"], item.path.name)
        source_artifact = item.document["artifact"]
        reports.append({
            "backend_kind": backend["kind"],
            "qualification_generation": item.qualification_generation,
            "evidence_basis": item.basis,
            "runtime_label": backend["runtime_label"],
            "tested_configurations": backend["tested_configurations"],
            "soak_seconds": tests["bounded-soak"]["requested_seconds"],
            "report_sha256": sha256_file(item.path),
            "source": {
                "release_tag": (
                    tag if item.basis == "fresh" else item.source_release_tag
                ),
                "artifact_sha256": source_artifact["sha256"],
                "source_revision": source_artifact["source_revision"],
                "worker_version": source_artifact["worker_version"],
            },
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
            "worker_version": artifact.worker_version,
            "qualification_policy_sha256": artifact.policy_sha256,
        },
        "required_backend_kinds": list(policy.required_backend_kinds),
        "qualification_generations": {
            kind: policy.qualification_generations[kind].identifier
            for kind in policy.required_backend_kinds
        },
        "required_configurations": {
            kind: list(names)
            for kind, names in policy.required_configurations.items()
        },
        "required_backend_identity": policy.required_backend_identity,
        "required_archive_files": policy.required_archive_files,
        "reports": reports,
    }


def validate_attestation_policy_snapshot(
    attestation: dict[str, Any], policy: ProfilePolicy
) -> dict[str, str]:
    """Require the aggregate's policy summary to match the tagged policy."""
    expected_generations = {
        kind: policy.qualification_generations[kind].identifier
        for kind in policy.required_backend_kinds
    }
    if attestation["required_backend_kinds"] != list(policy.required_backend_kinds):
        raise PromotionError("release attestation has the wrong required backends")
    if attestation["qualification_generations"] != expected_generations:
        raise PromotionError("release attestation has the wrong generations")
    if attestation["required_configurations"] != {
        kind: list(names) for kind, names in policy.required_configurations.items()
    }:
        raise PromotionError("release attestation has the wrong configurations")
    if attestation["required_backend_identity"] != policy.required_backend_identity:
        raise PromotionError("release attestation has the wrong backend identity")
    if attestation["required_archive_files"] != policy.required_archive_files:
        raise PromotionError("release attestation has the wrong archive files")
    return expected_generations


def validate_attestation_reports(
    summaries: Any,
    policy: ProfilePolicy,
    expected_generations: dict[str, str],
    release: dict[str, Any],
    tag: str,
) -> None:
    """Validate the complete per-backend evidence lineage summary."""
    if not isinstance(summaries, list):
        raise PromotionError("release attestation reports are not an array")
    summaries_by_kind = {}
    for index, value in enumerate(summaries):
        summary = require_exact_keys(
            value,
            {
                "backend_kind", "qualification_generation", "evidence_basis",
                "runtime_label", "tested_configurations", "soak_seconds",
                "report_sha256", "source",
            },
            f"release attestation report {index}",
        )
        kind = summary["backend_kind"]
        if kind in summaries_by_kind:
            raise PromotionError("release attestation has duplicate backend reports")
        summaries_by_kind[kind] = summary
        if (
            kind not in expected_generations
            or summary["qualification_generation"] != expected_generations[kind]
        ):
            raise PromotionError("release attestation report has the wrong generation")
        if summary["evidence_basis"] not in ("fresh", "inherited"):
            raise PromotionError("release attestation report has invalid evidence basis")
        if (
            not isinstance(summary["runtime_label"], str)
            or not RUNTIME_LABEL_PATTERN.fullmatch(summary["runtime_label"])
            or not isinstance(summary["tested_configurations"], list)
            or not summary["tested_configurations"]
            or not isinstance(summary["soak_seconds"], int)
            or isinstance(summary["soak_seconds"], bool)
            or summary["soak_seconds"] < policy.minimum_soak_seconds
            or not isinstance(summary["report_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", summary["report_sha256"])
        ):
            raise PromotionError("release attestation report summary is invalid")
        source = require_exact_keys(
            summary["source"],
            {"release_tag", "artifact_sha256", "source_revision", "worker_version"},
            f"release attestation report {index} source",
        )
        if (
            not isinstance(source["release_tag"], str)
            or not TAG_PATTERN.fullmatch(source["release_tag"])
            or not isinstance(source["artifact_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", source["artifact_sha256"])
            or not isinstance(source["source_revision"], str)
            or not REVISION_PATTERN.fullmatch(source["source_revision"])
            or not isinstance(source["worker_version"], str)
            or not RUNTIME_LABEL_PATTERN.fullmatch(source["worker_version"])
        ):
            raise PromotionError("release attestation report source is invalid")
        if summary["evidence_basis"] == "fresh" and source != {
            "release_tag": tag,
            "artifact_sha256": release["artifact_sha256"],
            "source_revision": release["source_revision"],
            "worker_version": release["worker_version"],
        }:
            raise PromotionError("fresh attestation evidence has the wrong source")
    if set(summaries_by_kind) != set(policy.required_backend_kinds):
        raise PromotionError("release attestation does not cover required backends")


def validate_attestation_binding(
    attestation_path: pathlib.Path,
    archive: pathlib.Path,
    tag: str,
    expected_revision: str,
    policy_path: pathlib.Path,
) -> None:
    """Confirm that a staged aggregate names the candidate and full policy."""
    if not TAG_PATTERN.fullmatch(tag):
        raise PromotionError("release tag is invalid")
    if not REVISION_PATTERN.fullmatch(expected_revision):
        raise PromotionError("expected source revision is invalid")
    attestation = require_exact_keys(
        load_json(attestation_path, "release attestation"),
        {
            "schema_version",
            "generated_at",
            "status",
            "qualification_state",
            "release",
            "required_backend_kinds",
            "qualification_generations",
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
            "qualification_policy_sha256",
        },
        "release attestation artifact",
    )
    artifact = read_artifact_metadata(archive)
    if artifact.source_revision != expected_revision:
        raise PromotionError("packaged source revision does not match release tag")
    policy = load_policy(policy_path, artifact.profile)
    if artifact.policy_sha256 != sha256_file(policy_path):
        raise PromotionError("packaged release policy differs from promotion policy")
    if release["tag"] != tag:
        raise PromotionError("release attestation has the wrong tag")
    if release["artifact_name"] != archive.name:
        raise PromotionError("release attestation has the wrong artifact name")
    if release["artifact_sha256"] != sha256_file(archive):
        raise PromotionError("release attestation has the wrong artifact digest")
    if (
        release["profile"] != artifact.profile
        or release["source_revision"] != artifact.source_revision
        or release["worker_version"] != artifact.worker_version
        or release["qualification_policy_sha256"] != artifact.policy_sha256
    ):
        raise PromotionError("release attestation has the wrong artifact metadata")
    expected_generations = validate_attestation_policy_snapshot(attestation, policy)
    validate_attestation_reports(
        attestation["reports"], policy, expected_generations, release, tag
    )


# Command-line orchestration

def parse_inherited_report(value: str) -> InheritedReport:
    """Parse SOURCE-TAG=REPORT without treating the tag as evidence itself."""
    source_tag, separator, path_text = value.partition("=")
    if not separator or not TAG_PATTERN.fullmatch(source_tag) or not path_text:
        raise argparse.ArgumentTypeError(
            "inherited evidence must have the form SOURCE-TAG=REPORT"
        )
    return InheritedReport(source_tag, pathlib.Path(path_text))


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
    aggregate.add_argument(
        "--inherit",
        action="append",
        default=[],
        type=parse_inherited_report,
        metavar="SOURCE-TAG=REPORT",
        help="reuse a compatible report and record its originating release",
    )
    aggregate.add_argument("reports", nargs="*", type=pathlib.Path)
    verify = commands.add_parser(
        "verify-binding", help="recheck an attestation against an archive"
    )
    verify.add_argument("--archive", required=True, type=pathlib.Path)
    verify.add_argument("--tag", required=True)
    verify.add_argument("--source-revision", required=True)
    verify.add_argument("--policy", required=True, type=pathlib.Path)
    verify.add_argument("attestation", type=pathlib.Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(argv)
    try:
        if arguments.command == "verify-binding":
            validate_attestation_binding(
                arguments.attestation,
                arguments.archive,
                arguments.tag,
                arguments.source_revision,
                arguments.policy,
            )
            return 0
        policy, artifact, digest, evidence = validate_evidence_set(
            arguments.policy,
            arguments.archive,
            arguments.tag,
            arguments.source_revision,
            arguments.reports,
            arguments.inherit,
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
