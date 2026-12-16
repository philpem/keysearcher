#!/usr/bin/env python3
"""Check the optional provider's exported ABI and origin-relative RUNPATH."""

import argparse
import pathlib
import subprocess
import sys


def output(command: list[str]) -> str:
    return subprocess.run(
        command, check=True, text=True, stdout=subprocess.PIPE
    ).stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=pathlib.Path)
    arguments = parser.parse_args()

    exports = output(["nm", "-D", "--defined-only", str(arguments.library)])
    exported_names = {
        line.split()[-1] for line in exports.splitlines() if line.split()
    }
    expected = {
        "keysearcher_gpu_performance_provider_query",
        "keysearcher_gpu_provider_query",
    }
    if exported_names != expected:
        print(
            f"unexpected provider exports: {sorted(exported_names)}",
            file=sys.stderr,
        )
        return 1

    dynamic = output(["readelf", "-d", str(arguments.library)])
    for dependency in ("libsycl.so", "libze_loader.so"):
        if dependency not in dynamic:
            print(f"provider does not depend on {dependency}", file=sys.stderr)
            return 1
    runpaths = [line for line in dynamic.splitlines() if "RUNPATH" in line]
    if len(runpaths) != 1 or "[$ORIGIN/intel]" not in runpaths[0]:
        print(f"unexpected provider RUNPATH: {runpaths}", file=sys.stderr)
        return 1
    if any("RPATH" in line and "RUNPATH" not in line for line in dynamic.splitlines()):
        print("provider contains legacy RPATH", file=sys.stderr)
        return 1

    sections = output(["readelf", "-SW", str(arguments.library)])
    if "__CLANG_OFFLOAD_BUNDLE__" not in sections or ".tgtimg" not in sections:
        print("provider does not contain a compiled SYCL device image", file=sys.stderr)
        return 1
    print(runpaths[0].strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
