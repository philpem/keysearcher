# MultiGPU AppImage third-party components

The AppImage is a beta package. AMD HIP and Intel SYCL providers are included
for remote hardware testing; they are compile-tested but not yet hardware
qualified. The host must provide its vendor kernel driver and the low-level
user-space libraries installed with that driver.

| Component | Pinned version | Licence | Upstream |
| --- | --- | --- | --- |
| AMD HIP/ROCm runtime | 7.2.1 | Component licences and notices included in `licenses/amd` | https://github.com/ROCm/hip |
| AMD Code Object Manager (COMGR) | 3.0.0 (ROCm 7.2.1) | Apache-2.0 WITH LLVM-exception | https://github.com/ROCm/llvm-project/tree/amd-staging/amd/comgr |
| Intel DPC++/SYCL and Unified Runtime | 2026.2.1 | Intel and third-party notices included in `licenses/intel` | https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html |
| Intel Unified Memory Framework | 1.2.0 | MIT and third-party notices included in `licenses/intel` | https://github.com/oneapi-src/unified-memory-framework |
| Intel TCM/hwloc runtime | 1.6.0 | Component and third-party notices included in `licenses/intel` | https://github.com/open-mpi/hwloc |
| AppImage type-2 runtime | 20251108 | MIT | https://github.com/AppImage/type2-runtime |

The NVIDIA CUDA runtime, curl and OpenSSL notices from the core worker are
retained under `licenses/core`. `RUNTIME_MANIFEST.sha256` in each provider
runtime directory records the exact relocated library bytes after their
origin-only RUNPATH is applied.

The host-owned boundary includes the GNU C and C++ runtimes, `libdrm`, ELF,
NUMA and compression support libraries, and the Intel Level Zero loader. The
Intel compute-driver installation must provide `libze_loader.so.1` and its
hardware-matched `libze_intel_gpu.so.1`; the AMD installation must provide a
working `amdgpu`/Kernel Fusion Driver interface. These components are omitted
because they must remain compatible with the target kernel and GPU driver, not
because their presence can be assumed from an ordinary graphics desktop.
