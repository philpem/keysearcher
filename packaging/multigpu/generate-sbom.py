#!/usr/bin/env python3
"""Generate a small SPDX 2.3 file inventory for the assembled AppDir."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib


def file_digest(path: pathlib.Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    """Inventory the complete AppDir and its externally sourced runtimes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("appdir", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--version", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument(
        "--provider",
        action="append",
        choices=("amd", "intel"),
        dest="providers",
        help="record only this provider (repeatable; default: both)",
    )
    parser.add_argument(
        "--package-name",
        choices=("amd-cuda", "multigpu"),
        default="multigpu",
    )
    arguments = parser.parse_args()
    selected_providers = set(arguments.providers or ("amd", "intel"))

    files = []
    for path in sorted(arguments.appdir.rglob("*")):
        if not path.is_file() or path == arguments.output:
            continue
        relative = path.relative_to(arguments.appdir).as_posix()
        identifier = "SPDXRef-File-" + hashlib.sha256(
            relative.encode("utf-8")
        ).hexdigest()[:16]
        files.append(
            {
                "SPDXID": identifier,
                "fileName": "./" + relative,
                "licenseConcluded": "NOASSERTION",
                "copyrightText": "NOASSERTION",
                "checksums": [
                    {
                        "algorithm": "SHA1",
                        "checksumValue": file_digest(path, "sha1"),
                    },
                    {
                        "algorithm": "SHA256",
                        "checksumValue": file_digest(path, "sha256"),
                    },
                ],
            }
        )

    verification_code = hashlib.sha1(
        "".join(
            sorted(
                entry["checksums"][0]["checksumValue"] for entry in files
            )
        ).encode("ascii")
    ).hexdigest()
    document = {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": (
            f"keysearcher-{arguments.version}-{arguments.package_name}-appimage"
        ),
        "documentNamespace": (
            "https://github.com/philpem/keysearcher/spdx/"
            + arguments.source_revision
            + f"/{arguments.package_name}-appimage-"
            + verification_code
        ),
        "creationInfo": {
            # Match the package SOURCE_DATE_EPOCH so rebuilding identical
            # inputs does not change the inventory bytes.
            "created": "2026-12-13T00:00:00Z",
            "creators": ["Tool: keysearcher-generate-sbom.py"],
        },
        "packages": [
            {
                "name": f"keysearcher-{arguments.package_name}-appimage",
                "SPDXID": "SPDXRef-Package-Keysearcher",
                "versionInfo": arguments.version,
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": True,
                "licenseConcluded": "NOASSERTION",
                "licenseDeclared": "GPL-3.0-or-later",
                "copyrightText": "NOASSERTION",
                "packageVerificationCode": {
                    "packageVerificationCodeValue": verification_code
                },
            }
        ],
        "files": files,
        "relationships": [
            {
                "spdxElementId": "SPDXRef-Package-Keysearcher",
                "relationshipType": "CONTAINS",
                "relatedSpdxElement": entry["SPDXID"],
            }
            for entry in files
        ],
    }
    components = []
    if "amd" in selected_providers:
        components.append(
            (
                "AMD HIP runtime closure",
                "7.2.1",
                "NOASSERTION",
                "https://github.com/ROCm/hip",
            )
        )
    if "intel" in selected_providers:
        components.append(
            (
                "Intel DPC++ SYCL runtime",
                "2026.2.1",
                "NOASSERTION",
                "https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html",
            )
        )
    components.append(
        (
            "AppImage type-2 runtime",
            "20251108",
            "MIT",
            "https://github.com/AppImage/type2-runtime",
        )
    )
    for index, (name, version, license_id, source) in enumerate(components):
        identifier = f"SPDXRef-Dependency-{index}"
        document["packages"].append(
            {
                "name": name,
                "SPDXID": identifier,
                "versionInfo": version,
                "downloadLocation": source,
                "filesAnalyzed": False,
                "licenseConcluded": license_id,
                "licenseDeclared": license_id,
                "copyrightText": "NOASSERTION",
            }
        )
        document["relationships"].append(
            {
                "spdxElementId": "SPDXRef-Package-Keysearcher",
                "relationshipType": "DEPENDS_ON",
                "relatedSpdxElement": identifier,
            }
        )
    arguments.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
