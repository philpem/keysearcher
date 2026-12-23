# Windows third-party components

The Windows x86-64 worker includes the following third-party component in the
executable:

| Component | Version | Licence | Source |
| --- | --- | --- | --- |
| CUDA runtime | 12.9.1 | NVIDIA CUDA Toolkit EULA | https://developer.nvidia.com/cuda-toolkit |

The CUDA runtime is statically linked. The host supplies the NVIDIA display
driver when CUDA hardware is available; systems without a usable NVIDIA driver
continue with the CPU backend. The release archive includes the CUDA Toolkit
EULA as `NVIDIA-CUDA-EULA.txt`.
