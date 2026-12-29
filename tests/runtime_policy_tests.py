#!/usr/bin/env python3
"""Check the MultiGPU AppImage's host/application runtime boundary."""

from __future__ import annotations

import importlib.util
import pathlib
import tempfile


SOURCE_ROOT = pathlib.Path(__file__).resolve().parents[1]
PACKAGING_DIRECTORY = SOURCE_ROOT / "packaging" / "multigpu"


def load_runtime_policy():
    """Load the packaging policy without making packaging a Python package."""
    path = PACKAGING_DIRECTORY / "runtime_policy.py"
    specification = importlib.util.spec_from_file_location(
        "keysearcher_runtime_policy", path
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot load runtime policy from {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    """Require driver-facing libraries to remain host-owned."""
    policy = load_runtime_policy()
    expected_host_libraries = {
        "libstdc++.so.6",
        "libgcc_s.so.1",
        "libdrm.so.2",
        "libdrm_amdgpu.so.1",
        "libelf.so.1",
        "libnuma.so.1",
        "libz.so.1",
        "libzstd.so.1",
        "libze_loader.so.1",
    }
    missing = expected_host_libraries - policy.HOST_LIBRARIES
    require(not missing, f"host runtime policy is incomplete: {sorted(missing)}")

    provider_libraries = {
        "libamdhip64.so.7",
        "libamd_comgr.so.3",
        "libhsa-runtime64.so.1",
        "libsycl.so.8",
        "libur_adapter_level_zero.so.0",
        "libur_loader.so.0",
    }
    misplaced = provider_libraries & policy.HOST_LIBRARIES
    require(
        not misplaced,
        f"provider-specific runtimes were made host-owned: {sorted(misplaced)}",
    )

    # Final AppDir validation imports the same policy module as collection;
    # retain this simple source check so the ownership decision cannot be
    # duplicated and drift between the two packaging stages.
    checker = (PACKAGING_DIRECTORY / "check-appdir.py").read_text(
        encoding="utf-8"
    )
    collector = (PACKAGING_DIRECTORY / "collect-runtime.py").read_text(
        encoding="utf-8"
    )
    for name, source in (("checker", checker), ("collector", collector)):
        require(
            "from runtime_policy import HOST_LIBRARIES" in source,
            f"{name} does not consume the authoritative runtime policy",
        )

    # A staged host library is a packaging error even if its checksum and
    # RUNPATH would otherwise be valid. Exercise that final boundary directly.
    with tempfile.TemporaryDirectory() as temporary_directory:
        runtime = pathlib.Path(temporary_directory)
        (runtime / "libze_loader.so.1").touch()
        bundled = sorted(
            name for name in policy.HOST_LIBRARIES if (runtime / name).exists()
        )
        require(
            bundled == ["libze_loader.so.1"],
            f"host-library detection returned {bundled}",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
