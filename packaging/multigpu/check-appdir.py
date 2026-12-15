#!/usr/bin/env python3
"""Verify the AppDir provider boundary before creating an AppImage."""

from __future__ import annotations

import argparse
import pathlib
import stat
import subprocess


PROVIDERS = {
    "libkeysearcher_gpu_hip.so": "amd",
    "libkeysearcher_gpu_sycl.so": "intel",
}

# ELF dependency walkers cannot see libraries which a vendor runtime opens by
# name. Keep that packaging knowledge explicit and verify it after assembly.
REQUIRED_DYNAMIC_LIBRARIES = {
    "amd": frozenset({"libamd_comgr.so.3"}),
    "intel": frozenset(
        {
            "libur_adapter_level_zero.so.0",
            "libur_adapter_level_zero_v2.so.0",
        }
    ),
}


def output(*command: str) -> str:
    return subprocess.run(
        command, check=True, text=True, stdout=subprocess.PIPE
    ).stdout


def main() -> int:
    """Validate provider placement, permissions and private dependencies."""
    parser = argparse.ArgumentParser()
    parser.add_argument("appdir", type=pathlib.Path)
    parser.add_argument(
        "--provider",
        action="append",
        choices=sorted(REQUIRED_DYNAMIC_LIBRARIES),
        dest="providers",
        help="validate only this provider (repeatable; default: all)",
    )
    arguments = parser.parse_args()
    providers = arguments.appdir / "usr/bin/keysearcher-providers"
    selected_providers = set(arguments.providers or REQUIRED_DYNAMIC_LIBRARIES)
    for name, vendor in PROVIDERS.items():
        if vendor not in selected_providers:
            continue
        path = providers / name
        if not path.exists():
            raise SystemExit(f"provider is missing: {path}")
        metadata = path.lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_mode & 0o022:
            raise SystemExit(f"provider is not an immutable regular file: {path}")
        expected = f"$ORIGIN/{vendor}"
        if output("patchelf", "--print-rpath", str(path)).strip() != expected:
            raise SystemExit(f"provider has wrong RUNPATH: {path}")
        runtime = providers / vendor
        if not (runtime / "RUNTIME_MANIFEST.sha256").is_file():
            raise SystemExit(f"provider runtime manifest missing: {runtime}")
        missing = sorted(
            name
            for name in REQUIRED_DYNAMIC_LIBRARIES[vendor]
            if not (runtime / name).is_file()
        )
        if missing:
            raise SystemExit(
                f"provider runtime is missing dynamically loaded libraries: "
                f"{', '.join(missing)}"
            )
        subprocess.run(
            ["sha256sum", "--check", "RUNTIME_MANIFEST.sha256"],
            cwd=runtime,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for dependency in runtime.iterdir():
            if dependency.is_symlink():
                raise SystemExit(f"runtime closure contains a symlink: {dependency}")
            if not dependency.is_file():
                raise SystemExit(
                    f"runtime closure contains a non-file: {dependency}"
                )
            metadata = dependency.stat()
            if metadata.st_mode & 0o022:
                raise SystemExit(
                    f"runtime dependency is group/other writable: {dependency}"
                )
            if dependency.name != "RUNTIME_MANIFEST.sha256":
                runpath = output(
                    "patchelf", "--print-rpath", str(dependency)
                ).strip()
                if runpath != "$ORIGIN":
                    raise SystemExit(
                        f"runtime library lacks origin-only RUNPATH: {dependency}"
                    )
    app_run = arguments.appdir / "AppRun"
    text = app_run.read_text(encoding="utf-8")
    if "LD_LIBRARY_PATH" in text or "LD_PRELOAD" in text:
        raise SystemExit("AppRun alters a dynamic-loader environment variable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
