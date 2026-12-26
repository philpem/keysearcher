"""Regression tests for release-candidate promotion policy."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import pathlib
import sys
import tarfile
import tempfile
import unittest
from unittest import mock


ROOT = pathlib.Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "validate-release-promotion.py"
POLICY = ROOT / "packaging" / "release-qualification-policy.json"
PROMOTION_WORKFLOW = ROOT / ".github" / "workflows" / "promote-release.yml"
PREVIOUS_FPGA_FILENAME = (
    "cmd05_fibre_ctrl400_quad_protocol_v3_match_batch_0002000B.bit"
)
PREVIOUS_FPGA_BITFILE = (
    ROOT
    / "fpga"
    / "bitstreams"
    / PREVIOUS_FPGA_FILENAME
)
FPGA_FILENAME = (
    "cmd05_fibre_ctrl304_cslow_shareda_p72_staged_onehot_280_vco1120_"
    "00020015.bit"
)
FPGA_BITFILE = (
    ROOT
    / "fpga"
    / "bitstreams"
    / FPGA_FILENAME
)
FPGA_PROVIDER_VERSION = "fpga-uart-v3.build-00020015"
FPGA_CONFIGURATION_CLASS = (
    "fpga-uart-v3.build-00020015.tiles-4.lanes-304.clocks-"
    "100000000-280000000.features-0000007f"
)
SPEC = importlib.util.spec_from_file_location("validate_release_promotion", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load release promotion validator")
promotion = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = promotion
SPEC.loader.exec_module(promotion)

TAG = "v1.2.3"
SOURCE_REVISION = "1" * 40
PROFILE = "core-linux-x86_64"
WORKER_VERSION = "1.2.3"
QUALIFICATION_GENERATIONS = {
    "cpu": "cpu-bitslice-v1",
    "cuda": "cuda-word-bitsliced-v2",
    "fpga": "fpga-uart-v3-build-00020015",
}
V081_REVISION = "d19d2e6c945c6f0a6b0381932f5df159e6621fb6"
BETA5_REVISION = "d349b5e57f7ae92bc03dc84b5ce290225fcf8530"
TEST_TAG_REVISIONS = {
    "v0.8.0-beta.5": BETA5_REVISION,
    "v0.8.1": V081_REVISION,
    "v1.2.2": SOURCE_REVISION,
}


def test_tag_revision(tag: str) -> str:
    return TEST_TAG_REVISIONS[tag]


def conformance_evidence() -> dict:
    return {
        "smoke": {
            "positive": {"candidates_tested": 1, "candidates_found": 1},
            "negative": {"candidates_tested": 1, "candidates_found": 0},
        },
        "maximum_fibre": {
            "positive": {
                "candidates_tested": promotion.MAXIMUM_FIBRE_CANDIDATES,
                "candidates_found": 1,
            },
            "negative": {"candidates_tested": 1, "candidates_found": 0},
        },
    }


def cpu_configuration(name: str) -> dict:
    implementation, _, thread_text = name.partition("-threads-")
    threads = int(thread_text)
    version = f"cpu-{implementation}-bitslice-v1"
    return {
        "name": name,
        "provider_version": version,
        "configuration_class": f"{version}.threads-{threads}",
        "cpu_implementation": implementation,
        "cpu_threads": threads,
    }


def qualification_report(kind: str, digest: str) -> dict:
    if kind == "cpu":
        configuration_names = list(promotion.CPU_CONFIGURATIONS)
        metadata = [cpu_configuration(name) for name in configuration_names]
        provider_version = None
        configuration_class = None
    else:
        configuration_names = ["selected"]
        if kind == "fpga":
            provider_version = FPGA_PROVIDER_VERSION
            configuration_class = FPGA_CONFIGURATION_CLASS
        else:
            provider_version = f"{kind}-provider-v1"
            configuration_class = f"{kind}-class-v1"
        metadata = [{
            "name": "selected",
            "provider_version": provider_version,
            "configuration_class": configuration_class,
        }]
    return {
        "schema_version": 2,
        "generated_at": "2026-12-14T00:00:00Z",
        "status": "pass",
        "qualification_state": "hardware-conformance-tested",
        "artifact": {
            "sha256": digest,
            "source_revision": SOURCE_REVISION,
            "worker_version": WORKER_VERSION,
            "profile": PROFILE,
        },
        "backend": {
            "kind": kind,
            "qualification_generation": QUALIFICATION_GENERATIONS[kind],
            "provider_version": provider_version,
            "configuration_class": configuration_class,
            "tested_configurations": metadata,
            "runtime_label": "runtime-1.2.3",
        },
        "tests": [
            {
                "name": "backend-conformance",
                "status": "pass",
                "configurations": [
                    {"name": name, "evidence": conformance_evidence()}
                    for name in configuration_names
                ],
            },
            {
                "name": "bounded-soak",
                "status": "pass",
                "requested_seconds": 600,
                "elapsed_seconds": 600.25,
                "iterations": 2,
            },
        ],
        "failure": None,
    }


def legacy_qualification_report(
    kind: str, source_revision: str, worker_version: str
) -> dict:
    """Build a schema-v1 report from an explicitly allowlisted release."""
    document = qualification_report(kind, "2" * 64)
    document["schema_version"] = 1
    document["artifact"]["source_revision"] = source_revision
    document["artifact"]["worker_version"] = worker_version
    document["backend"].pop("qualification_generation")
    return document


def create_archive(
    directory: pathlib.Path, bitfile: pathlib.Path = FPGA_BITFILE,
    include_previous_bitfile: bool = False,
    qualification_policy: pathlib.Path = POLICY,
) -> pathlib.Path:
    root = directory / "keysearcher-v1.2.3-linux-x86_64"
    root.mkdir()
    (root / "RELEASE_PROFILE").write_text(PROFILE + "\n", encoding="ascii")
    (root / "SOURCE_REVISION").write_text(
        SOURCE_REVISION + "\n", encoding="ascii"
    )
    (root / "VERSION").write_text(WORKER_VERSION + "\n", encoding="ascii")
    (root / "RELEASE_QUALIFICATION_POLICY.json").write_bytes(
        qualification_policy.read_bytes()
    )
    archive = directory / "keysearcher-v1.2.3-linux-x86_64.tar.gz"
    with tarfile.open(archive, "w:gz") as package:
        package.add(root, arcname=root.name)
        package.add(
            bitfile,
            arcname=f"{root.name}/fpga/bitstreams/{FPGA_FILENAME}",
        )
        if include_previous_bitfile:
            package.add(
                PREVIOUS_FPGA_BITFILE,
                arcname=(
                    f"{root.name}/fpga/bitstreams/{PREVIOUS_FPGA_FILENAME}"
                ),
            )
    return archive


def write_report(directory: pathlib.Path, name: str, document: dict) -> pathlib.Path:
    path = directory / f"{name}.qualification.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


class ReleasePromotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.archive_temporary = tempfile.TemporaryDirectory()
        archive_directory = pathlib.Path(cls.archive_temporary.name)
        cls.shared_archive = create_archive(archive_directory)
        cls.shared_digest = hashlib.sha256(
            cls.shared_archive.read_bytes()
        ).hexdigest()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.archive_temporary.cleanup()

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = pathlib.Path(self.temporary.name)
        self.archive = self.shared_archive
        self.digest = self.shared_digest
        self.documents = {
            kind: qualification_report(kind, self.digest)
            for kind in ("cpu", "cuda", "fpga")
        }
        self.paths = {
            kind: write_report(self.directory, kind, document)
            for kind, document in self.documents.items()
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def validate(self, paths: list[pathlib.Path] | None = None):
        return promotion.validate_evidence_set(
            POLICY,
            self.archive,
            TAG,
            SOURCE_REVISION,
            paths if paths is not None else list(self.paths.values()),
        )

    def replace_report(self, kind: str, document: dict) -> pathlib.Path:
        path = write_report(self.directory, kind, document)
        self.paths[kind] = path
        return path

    def test_tag_resolution_uses_fully_qualified_ref(self) -> None:
        completed = promotion.subprocess.CompletedProcess(
            args=[], returncode=0, stdout=SOURCE_REVISION + "\n", stderr=""
        )
        with mock.patch.object(
            promotion.subprocess, "run", return_value=completed
        ) as run:
            self.assertEqual(
                promotion.resolve_tag_revision(TAG, ROOT), SOURCE_REVISION
            )
        self.assertEqual(
            run.call_args.args[0],
            [
                "git",
                "-C",
                str(ROOT),
                "rev-parse",
                "--verify",
                f"refs/tags/{TAG}^{{commit}}",
            ],
        )

    def test_promotion_workflow_checks_out_exact_tag_and_passes_revision(self) -> None:
        workflow = PROMOTION_WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("ref: refs/tags/${{ inputs.tag }}", workflow)
        self.assertIn("--source-revision \"$source_revision\"", workflow)

    def test_complete_policy_writes_release_qualified_attestation(self) -> None:
        policy, artifact, digest, evidence = self.validate()
        attestation = promotion.build_attestation(
            policy, artifact, self.archive.name, digest, TAG, evidence
        )
        self.assertEqual(attestation["status"], "pass")
        self.assertEqual(
            attestation["qualification_state"], "release-qualified"
        )
        self.assertEqual(
            attestation["required_backend_kinds"], ["cpu", "cuda", "fpga"]
        )
        self.assertEqual(attestation["release"]["artifact_sha256"], self.digest)
        self.assertEqual(len(attestation["reports"]), 3)

    def test_missing_and_duplicate_backends_are_rejected(self) -> None:
        with self.assertRaisesRegex(promotion.PromotionError, "missing"):
            self.validate([self.paths["cpu"], self.paths["cuda"]])
        duplicate = write_report(
            self.directory, "cuda-copy", self.documents["cuda"]
        )
        with self.assertRaisesRegex(promotion.PromotionError, "duplicate"):
            self.validate(list(self.paths.values()) + [duplicate])

    def test_unchanged_generations_can_inherit_legacy_evidence(self) -> None:
        cpu = write_report(
            self.directory,
            "legacy-cpu",
            legacy_qualification_report(
                "cpu", V081_REVISION, "0.8.1"
            ),
        )
        fpga = write_report(
            self.directory,
            "legacy-fpga",
            legacy_qualification_report(
                "fpga", V081_REVISION, "0.8.1"
            ),
        )
        inherited = [
            promotion.InheritedReport("v0.8.1", cpu),
            promotion.InheritedReport("v0.8.1", fpga),
        ]

        policy, artifact, digest, evidence = promotion.validate_evidence_set(
            POLICY,
            self.archive,
            TAG,
            SOURCE_REVISION,
            [self.paths["cuda"]],
            inherited,
            test_tag_revision,
        )
        attestation = promotion.build_attestation(
            policy, artifact, self.archive.name, digest, TAG, evidence
        )
        reports = {
            report["backend_kind"]: report for report in attestation["reports"]
        }
        self.assertEqual(reports["cpu"]["evidence_basis"], "inherited")
        self.assertEqual(reports["cpu"]["source"]["release_tag"], "v0.8.1")
        self.assertEqual(reports["fpga"]["evidence_basis"], "inherited")
        self.assertEqual(reports["cuda"]["evidence_basis"], "fresh")
        self.assertEqual(
            reports["cpu"]["qualification_generation"], "cpu-bitslice-v1"
        )

    def test_inheritance_fails_closed_on_generation_or_legacy_source(self) -> None:
        changed_generation = copy.deepcopy(self.documents["cuda"])
        changed_generation["backend"]["qualification_generation"] = (
            "cuda-word-bitsliced-v1"
        )
        changed_path = write_report(
            self.directory, "changed-generation", changed_generation
        )
        with self.assertRaisesRegex(promotion.PromotionError, "generation"):
            promotion.validate_evidence_set(
                POLICY,
                self.archive,
                TAG,
                SOURCE_REVISION,
                [self.paths["cpu"], self.paths["fpga"]],
                [promotion.InheritedReport("v1.2.2", changed_path)],
                test_tag_revision,
            )

        stale_legacy = write_report(
            self.directory,
            "unapproved-legacy",
            legacy_qualification_report("cuda", V081_REVISION, "0.8.1"),
        )
        with self.assertRaisesRegex(promotion.PromotionError, "not approved"):
            promotion.validate_evidence_set(
                POLICY,
                self.archive,
                TAG,
                SOURCE_REVISION,
                [self.paths["cpu"], self.paths["fpga"]],
                [promotion.InheritedReport("v0.8.1", stale_legacy)],
                test_tag_revision,
            )

    def test_inherited_report_revision_must_match_source_tag(self) -> None:
        inherited = write_report(
            self.directory, "inherited-v2", self.documents["cuda"]
        )
        with self.assertRaisesRegex(promotion.PromotionError, "does not match"):
            promotion.validate_evidence_set(
                POLICY,
                self.archive,
                TAG,
                SOURCE_REVISION,
                [self.paths["cpu"], self.paths["fpga"]],
                [promotion.InheritedReport("v0.8.0-beta.5", inherited)],
                test_tag_revision,
            )

    def test_mismatched_artifact_fields_are_rejected(self) -> None:
        mutations = {
            "digest": ("sha256", "2" * 64, "digest"),
            "revision": ("source_revision", "2" * 40, "source revision"),
            "profile": ("profile", "other-profile", "release profile"),
        }
        for label, (field, value, diagnostic) in mutations.items():
            with self.subTest(label=label):
                document = copy.deepcopy(self.documents["cuda"])
                document["artifact"][field] = value
                self.replace_report("cuda", document)
                with self.assertRaisesRegex(promotion.PromotionError, diagnostic):
                    self.validate()
                self.replace_report("cuda", self.documents["cuda"])

    def test_wrong_backend_state_and_status_are_rejected(self) -> None:
        document = copy.deepcopy(self.documents["cuda"])
        document["backend"]["kind"] = "hip"
        self.replace_report("cuda", document)
        with self.assertRaisesRegex(promotion.PromotionError, "unexpected backend"):
            self.validate()

        document = copy.deepcopy(self.documents["cuda"])
        document["qualification_state"] = "startup-smoke-tested"
        self.replace_report("cuda", document)
        with self.assertRaisesRegex(promotion.PromotionError, "qualification state"):
            self.validate()

        document = copy.deepcopy(self.documents["cuda"])
        document["status"] = "fail"
        self.replace_report("cuda", document)
        with self.assertRaisesRegex(promotion.PromotionError, "did not pass"):
            self.validate()

    def test_reports_must_agree_on_worker_version(self) -> None:
        document = copy.deepcopy(self.documents["cuda"])
        document["artifact"]["worker_version"] = "0.8.1"
        self.replace_report("cuda", document)
        with self.assertRaisesRegex(promotion.PromotionError, "worker version"):
            self.validate()

    def test_required_fpga_identity_and_bitfile_are_enforced(self) -> None:
        mutations = {
            "provider_version": "fpga-uart-v3.build-0002000b",
            "configuration_class": "fpga-uart-v3.build-00020015.tiles-5",
        }
        for field, value in mutations.items():
            with self.subTest(field=field):
                document = copy.deepcopy(self.documents["fpga"])
                document["backend"][field] = value
                document["backend"]["tested_configurations"][0][field] = value
                self.replace_report("fpga", document)
                with self.assertRaisesRegex(
                    promotion.PromotionError, "required fpga identity"
                ):
                    self.validate()
        self.replace_report("fpga", self.documents["fpga"])

        bad_directory = self.directory / "bad-archive"
        bad_directory.mkdir()
        bad_bitfile = bad_directory / "wrong.bit"
        bad_bitfile.write_bytes(b"not the qualified FPGA image")
        bad_archive = create_archive(bad_directory, bad_bitfile)
        bad_digest = hashlib.sha256(bad_archive.read_bytes()).hexdigest()
        bad_reports = [
            write_report(
                self.directory,
                f"bad-{kind}",
                qualification_report(kind, bad_digest),
            )
            for kind in ("cpu", "cuda", "fpga")
        ]
        with self.assertRaisesRegex(promotion.PromotionError, "wrong digest"):
            promotion.validate_evidence_set(
                POLICY, bad_archive, TAG, SOURCE_REVISION, bad_reports
            )

    def test_archive_rejects_the_previous_fpga_bitfile(self) -> None:
        previous_directory = self.directory / "previous-archive"
        previous_directory.mkdir()
        previous_archive = create_archive(
            previous_directory, include_previous_bitfile=True
        )
        previous_digest = hashlib.sha256(
            previous_archive.read_bytes()
        ).hexdigest()
        previous_reports = [
            write_report(
                self.directory,
                f"previous-{kind}",
                qualification_report(kind, previous_digest),
            )
            for kind in ("cpu", "cuda", "fpga")
        ]
        with self.assertRaisesRegex(
            promotion.PromotionError, "FPGA bitfiles differ from policy"
        ):
            promotion.validate_evidence_set(
                POLICY, previous_archive, TAG, SOURCE_REVISION,
                previous_reports,
            )

    def test_policy_schema_requires_identity_and_archive_controls(self) -> None:
        policy_document = json.loads(POLICY.read_text(encoding="utf-8"))
        profile = policy_document["profiles"][PROFILE]
        profile.pop("required_backend_identity")
        incomplete_policy = self.directory / "incomplete-policy.json"
        incomplete_policy.write_text(
            json.dumps(policy_document), encoding="utf-8"
        )
        with self.assertRaisesRegex(promotion.PromotionError, "fields differ"):
            promotion.load_policy(incomplete_policy, PROFILE)

    def test_packaged_policy_must_match_promotion_policy(self) -> None:
        policy_document = json.loads(POLICY.read_text(encoding="utf-8"))
        policy_document["profiles"][PROFILE]["qualification_generations"]["cpu"][
            "id"
        ] = "cpu-different-generation"
        different_policy = self.directory / "different-policy.json"
        different_policy.write_text(json.dumps(policy_document), encoding="utf-8")
        archive_directory = self.directory / "different-policy-archive"
        archive_directory.mkdir()
        archive = create_archive(
            archive_directory, qualification_policy=different_policy
        )
        with self.assertRaisesRegex(promotion.PromotionError, "differs"):
            promotion.validate_evidence_set(
                POLICY, archive, TAG, SOURCE_REVISION, list(self.paths.values())
            )

    def test_short_soak_and_incomplete_conformance_are_rejected(self) -> None:
        document = copy.deepcopy(self.documents["cuda"])
        document["tests"][1]["requested_seconds"] = 599
        self.replace_report("cuda", document)
        with self.assertRaisesRegex(promotion.PromotionError, "soak is too short"):
            self.validate()

        document = copy.deepcopy(self.documents["cuda"])
        document["tests"][0]["configurations"][0]["evidence"][
            "maximum_fibre"
        ]["positive"]["candidates_tested"] = 1 << 22
        self.replace_report("cuda", document)
        with self.assertRaisesRegex(promotion.PromotionError, "expected"):
            self.validate()

    def test_incomplete_cpu_matrix_is_rejected(self) -> None:
        document = copy.deepcopy(self.documents["cpu"])
        document["backend"]["tested_configurations"].pop()
        document["tests"][0]["configurations"].pop()
        self.replace_report("cpu", document)
        with self.assertRaisesRegex(promotion.PromotionError, "SSE2/AVX2 matrix"):
            self.validate()

    def test_forbidden_identity_field_is_rejected(self) -> None:
        document = copy.deepcopy(self.documents["cuda"])
        document["backend"]["uuid"] = "physical-device-identity"
        self.replace_report("cuda", document)
        with self.assertRaisesRegex(promotion.PromotionError, "forbidden"):
            self.validate()

    def test_packaged_revision_must_match_tag_commit(self) -> None:
        with self.assertRaisesRegex(promotion.PromotionError, "release tag"):
            promotion.validate_evidence_set(
                POLICY, self.archive, TAG, "2" * 40, list(self.paths.values())
            )

    def test_attestation_binding_detects_candidate_replacement(self) -> None:
        policy, artifact, digest, evidence = self.validate()
        document = promotion.build_attestation(
            policy, artifact, self.archive.name, digest, TAG, evidence
        )
        attestation = self.directory / "release-qualification.json"
        attestation.write_text(json.dumps(document), encoding="utf-8")
        promotion.validate_attestation_binding(
            attestation, self.archive, TAG, SOURCE_REVISION, POLICY
        )

        document["release"]["artifact_sha256"] = "2" * 64
        attestation.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(promotion.PromotionError, "artifact digest"):
            promotion.validate_attestation_binding(
                attestation, self.archive, TAG, SOURCE_REVISION, POLICY
            )

    def test_attestation_binding_requires_tag_commit(self) -> None:
        policy, artifact, digest, evidence = self.validate()
        document = promotion.build_attestation(
            policy, artifact, self.archive.name, digest, TAG, evidence
        )
        attestation = self.directory / "wrong-tag-commit-attestation.json"
        attestation.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(promotion.PromotionError, "release tag"):
            promotion.validate_attestation_binding(
                attestation, self.archive, TAG, "2" * 40, POLICY
            )

    def test_attestation_binding_requires_complete_backend_lineage(self) -> None:
        policy, artifact, digest, evidence = self.validate()
        document = promotion.build_attestation(
            policy, artifact, self.archive.name, digest, TAG, evidence
        )
        document["reports"].pop()
        attestation = self.directory / "incomplete-attestation.json"
        attestation.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(promotion.PromotionError, "required backends"):
            promotion.validate_attestation_binding(
                attestation, self.archive, TAG, SOURCE_REVISION, POLICY
            )


if __name__ == "__main__":
    unittest.main()
