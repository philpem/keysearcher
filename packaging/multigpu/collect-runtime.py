#!/usr/bin/env python3
"""Collect and relocate one provider's non-system ELF dependency closure.

The provider itself is installed separately.  Dependencies reported by
lddtree are copied by SONAME into one private directory, given an origin-only
RUNPATH, and checked again after relocation.  glibc and its inseparable loader
components remain host responsibilities; vendor GPU runtimes, libstdc++ and
libgcc are package-owned.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import shutil
import stat
import subprocess


SYSTEM_LIBRARIES = frozenset(
    {
        "ld-linux-x86-64.so.2",
        "libc.so.6",
        "libdl.so.2",
        "libm.so.6",
        "libpthread.so.0",
        "libresolv.so.2",
        "librt.so.1",
        "libutil.so.1",
    }
)
SONAME_PATTERN = re.compile(r"\(SONAME\).*\[([^]]+)]")


class CollectionError(RuntimeError):
    """The runtime closure is incomplete or internally inconsistent."""


def output(*command: str) -> str:
    return subprocess.run(
        command, check=True, text=True, stdout=subprocess.PIPE
    ).stdout


def soname(path: pathlib.Path) -> str:
    dynamic = output("readelf", "-d", str(path))
    match = SONAME_PATTERN.search(dynamic)
    if match is None:
        return path.name
    name = match.group(1)
    if pathlib.PurePath(name).name != name:
        raise CollectionError(f"unsafe SONAME {name!r} in {path}")
    return name


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dependency_paths(root: pathlib.Path) -> list[pathlib.Path]:
    """Return the resolved dependency closure, excluding the root ELF."""
    lines = output("lddtree", "-l", str(root)).splitlines()
    paths: list[pathlib.Path] = []
    for line in lines:
        candidate = pathlib.Path(line.strip())
        if not candidate.is_absolute() or not candidate.exists():
            raise CollectionError(
                f"lddtree returned an unresolved dependency for {root}: {line!r}"
            )
        if candidate.resolve() != root.resolve():
            paths.append(candidate.resolve())
    return paths


def copy_dependency(source: pathlib.Path, destination: pathlib.Path) -> None:
    """Copy one non-system dependency under its declared ELF SONAME."""
    name = soname(source)
    if name in SYSTEM_LIBRARIES:
        return
    target = destination / name
    if target.exists():
        if sha256(target) != sha256(source):
            raise CollectionError(
                f"different libraries claim the same SONAME {name}"
            )
        return
    shutil.copyfile(source, target)
    target.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    subprocess.run(
        ["patchelf", "--set-rpath", "$ORIGIN", str(target)], check=True
    )


def verify_closure(destination: pathlib.Path) -> None:
    """Require every packaged dependency to resolve within the closure."""
    packaged = {path.name for path in destination.iterdir() if path.is_file()}
    for library in destination.iterdir():
        if not library.is_file():
            continue
        needed = output("patchelf", "--print-needed", str(library)).splitlines()
        unresolved = sorted(
            name
            for name in needed
            if name not in SYSTEM_LIBRARIES and name not in packaged
        )
        if unresolved:
            raise CollectionError(
                f"{library.name} has unpackaged dependencies: {unresolved}"
            )
        if output("patchelf", "--print-rpath", str(library)).strip() != "$ORIGIN":
            raise CollectionError(f"{library.name} lacks origin-only RUNPATH")


def write_manifest(destination: pathlib.Path) -> None:
    """Record the exact relocated bytes consumed by the assembly stage."""
    manifest = destination / "RUNTIME_MANIFEST.sha256"
    lines = [
        f"{sha256(path)}  {path.name}\n"
        for path in sorted(destination.iterdir())
        if path.is_file() and path != manifest
    ]
    manifest.write_text("".join(lines), encoding="ascii")
    manifest.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("destination", type=pathlib.Path)
    arguments = parser.parse_args()
    if not arguments.root.is_file():
        raise CollectionError(f"root ELF is not a regular file: {arguments.root}")
    if arguments.destination.exists():
        if not arguments.destination.is_dir():
            raise CollectionError(
                f"runtime destination is not a directory: {arguments.destination}"
            )
        if any(arguments.destination.iterdir()):
            raise CollectionError(
                f"runtime destination is not empty: {arguments.destination}"
            )
    arguments.destination.mkdir(parents=True, exist_ok=True)
    for dependency in dependency_paths(arguments.root):
        copy_dependency(dependency, arguments.destination)
    verify_closure(arguments.destination)
    write_manifest(arguments.destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
