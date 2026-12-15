# AMD + CUDA AppImage third-party components

The AppImage includes the statically linked NVIDIA CUDA backend and the AMD
HIP provider. The host must still provide the matching vendor kernel driver.

| Component | Pinned version | Licence | Upstream |
| --- | --- | --- | --- |
| AMD HIP/ROCm runtime | 7.2.1 | Component licences and notices included in `licenses/amd` | https://github.com/ROCm/hip |
| AMD Code Object Manager (COMGR) | 3.0.0 (ROCm 7.2.1) | Apache-2.0 WITH LLVM-exception | https://github.com/ROCm/llvm-project/tree/amd-staging/amd/comgr |
| AppImage type-2 runtime | 20251108 | MIT | https://github.com/AppImage/type2-runtime |

The NVIDIA CUDA runtime, curl and OpenSSL notices from the core worker are
retained under `licenses/core`. `RUNTIME_MANIFEST.sha256` in the AMD provider
runtime directory records the exact relocated library bytes after its
origin-only RUNPATH is applied.
