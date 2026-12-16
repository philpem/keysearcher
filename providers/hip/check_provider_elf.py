#!/usr/bin/env python3
"""Check the HIP provider's public ABI and package-owned runtime boundary."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys


ALLOWED_DEPENDENCIES = {
    "libamdhip64.so.7",
    "libc.so.6",
    "libgcc_s.so.1",
    "libm.so.6",
    "libstdc++.so.6",
}
EXPECTED_EXPORTS = {
    "keysearcher_gpu_provider_query",
    "keysearcher_gpu_performance_provider_query",
}


def command(*arguments: str) -> str:
    return subprocess.run(
        arguments, check=True, text=True, stdout=subprocess.PIPE
    ).stdout


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_provider_elf.py PROVIDER")
    provider = pathlib.Path(sys.argv[1])
    if not provider.is_file():
        raise SystemExit(f"provider is not a regular file: {provider}")

    symbols = command("nm", "-D", "--defined-only", str(provider))
    exported = {
        fields[-1]
        for line in symbols.splitlines()
        if len(fields := line.split()) >= 3
    }
    if exported != EXPECTED_EXPORTS:
        raise SystemExit(f"unexpected exported symbols: {sorted(exported)}")

    dynamic = command("readelf", "-d", str(provider))
    dependencies = set(re.findall(r"NEEDED.*\[([^]]+)]", dynamic))
    unexpected = sorted(dependencies - ALLOWED_DEPENDENCIES)
    if unexpected:
        raise SystemExit(f"unexpected runtime dependencies: {unexpected}")
    if "libamdhip64.so.7" not in dependencies:
        raise SystemExit("provider does not require the pinned HIP runtime ABI")
    legacy_rpaths = re.findall(r"\(RPATH\).*\[([^]]+)]", dynamic)
    if legacy_rpaths:
        raise SystemExit(f"legacy provider RPATH is forbidden: {legacy_rpaths}")
    runpaths = re.findall(r"\(RUNPATH\).*\[([^]]+)]", dynamic)
    if runpaths != ["$ORIGIN/amd"]:
        raise SystemExit(f"unexpected provider runpath: {runpaths}")

    print("HIP provider ELF boundary passed")
    print("runtime dependencies:", ", ".join(sorted(dependencies)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
