#!/usr/bin/env python3
"""Generate the small SPDX 2.3 software bill of materials for the core ELF."""

import argparse
import datetime
import hashlib
import json
import os
import pathlib


PACKAGES = (
    ("curl", "8.24.0", "curl", "https://curl.se/"),
    ("OpenSSL", "3.5.10", "Apache-2.0", "https://www.openssl.org/"),
    ("SQLite", "3.55.0", "blessing", "https://www.sqlite.org/"),
    ("CUDA runtime", "12.4.1", "LicenseRef-NVIDIA-CUDA", "https://developer.nvidia.com/cuda-toolkit"),
)


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    binary_hash = sha256(args.binary)
    source_date_epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
    created = datetime.datetime.fromtimestamp(
        source_date_epoch, datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")
    document = {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"keysearcher-core-{args.version}",
        "documentNamespace": f"https://github.com/philpem/keysearcher/spdx/{binary_hash}",
        "creationInfo": {
            "created": created,
            "creators": ["Tool: keysearcher-generate-sbom"],
        },
        "packages": [
            {
                "name": "keysearcher",
                "SPDXID": "SPDXRef-Package-keysearcher",
                "versionInfo": args.version,
                "downloadLocation": "NOASSERTION",
                "filesAnalyzed": False,
                "licenseConcluded": "GPL-3.0-or-later",
                "licenseDeclared": "GPL-3.0-or-later",
                "checksums": [{"algorithm": "SHA256", "checksumValue": binary_hash}],
            }
        ],
        "relationships": [],
    }
    for name, version, license_id, source in PACKAGES:
        identifier = "SPDXRef-Package-" + name.lower().replace(" ", "-")
        document["packages"].append(
            {
                "name": name,
                "SPDXID": identifier,
                "versionInfo": version,
                "downloadLocation": source,
                "filesAnalyzed": False,
                "licenseConcluded": license_id,
                "licenseDeclared": license_id,
            }
        )
        document["relationships"].append(
            {
                "spdxElementId": "SPDXRef-Package-keysearcher",
                "relationshipType": "DEPENDS_ON",
                "relatedSpdxElement": identifier,
            }
        )
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
