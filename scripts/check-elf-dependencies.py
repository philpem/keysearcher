#!/usr/bin/env python3
"""Enforce the documented host-library boundary of the core Linux ELF.

Static release dependencies must not silently become runtime prerequisites.
The allow-list describes glibc facilities that may remain dynamic across
supported linkers; any other DT_NEEDED entry or any RPATH/RUNPATH fails.
"""

import argparse
import pathlib
import re
import subprocess
import sys


NEEDED_PATTERN = re.compile(r"Shared library: \[([^]]+)]")


def read_allowlist(path: pathlib.Path) -> set[str]:
    libraries = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.partition("#")[0].strip()
        if entry:
            libraries.add(entry)
    if not libraries:
        raise ValueError(f"dependency allow-list is empty: {path}")
    return libraries


def inspect_dynamic_section(binary: pathlib.Path) -> str:
    result = subprocess.run(
        ["readelf", "--dynamic", str(binary)],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"readelf failed for {binary}: {result.stderr.strip()}"
        )
    return result.stdout


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=pathlib.Path)
    parser.add_argument("allowlist", type=pathlib.Path)
    args = parser.parse_args()

    allowed = read_allowlist(args.allowlist)
    dynamic_section = inspect_dynamic_section(args.binary)
    dependencies = set(NEEDED_PATTERN.findall(dynamic_section))
    unexpected = sorted(dependencies - allowed)
    if unexpected:
        print(
            "unexpected runtime libraries: " + ", ".join(unexpected),
            file=sys.stderr,
        )
        return 1
    if "libc.so.6" not in dependencies:
        print("core ELF does not expose its expected glibc boundary", file=sys.stderr)
        return 1
    if "(RPATH)" in dynamic_section or "(RUNPATH)" in dynamic_section:
        print("core ELF must not contain RPATH or RUNPATH", file=sys.stderr)
        return 1

    print("core ELF runtime libraries: " + ", ".join(sorted(dependencies)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(f"check-elf-dependencies: {error}", file=sys.stderr)
        sys.exit(2)
