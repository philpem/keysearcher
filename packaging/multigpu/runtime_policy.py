#!/usr/bin/env python3
"""Authoritative ownership policy for MultiGPU AppImage ELF libraries.

Keysearcher packages compiler and accelerator runtimes whose ABI must match the
provider build.  The host owns the operating-system ABI and hardware-facing
libraries which must remain compatible with its kernel and vendor GPU driver.
Keeping this distinction in one module lets collection and final AppDir
validation enforce the same boundary.
"""

from __future__ import annotations


# These SONAMEs must resolve from the target system.  The first group forms the
# supported Linux/glibc and compiler-runtime baseline.  The second group is
# shared with hardware-specific GPU drivers; packaging a build-host copy could
# make a target system's newer driver load against an incompatible dependency.
HOST_LIBRARIES = frozenset(
    {
        "ld-linux-x86-64.so.2",
        "libc.so.6",
        "libdl.so.2",
        "libm.so.6",
        "libpthread.so.0",
        "libresolv.so.2",
        "librt.so.1",
        "libutil.so.1",
        "libgcc_s.so.1",
        "libstdc++.so.6",
        "libdrm.so.2",
        "libdrm_amdgpu.so.1",
        "libelf.so.1",
        "libnuma.so.1",
        "libpciaccess.so.0",
        "libudev.so.1",
        "libz.so.1",
        "libzstd.so.1",
        "libze_loader.so.1",
    }
)
