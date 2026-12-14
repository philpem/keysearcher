# MultiGPU AppImage third-party components

The AppImage is a beta package. AMD HIP and Intel SYCL providers are included
for remote hardware testing; they are compile-tested but not yet hardware
qualified. The host must still provide the vendor kernel driver.

| Component | Pinned version | Licence | Upstream |
| --- | --- | --- | --- |
| AMD HIP/ROCm runtime | 7.2.1 | Component licences and notices included in `licenses/amd` | https://github.com/ROCm/hip |
| Intel DPC++/SYCL runtime | 2026.2.1 | Intel and third-party notices included in `licenses/intel` | https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler-download.html |
| Intel Level Zero loader | 1.36.0 (Ubuntu 22.04 package) | MIT | https://github.com/oneapi-src/level-zero |
| AppImage type-2 runtime | 20251108 | MIT | https://github.com/AppImage/type2-runtime |

The NVIDIA CUDA runtime, curl and OpenSSL notices from the core worker are
retained under `licenses/core`. `RUNTIME_MANIFEST.sha256` in each provider
runtime directory records the exact relocated library bytes after their
origin-only RUNPATH is applied.
