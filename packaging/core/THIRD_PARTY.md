# Core release dependencies

The core Linux ELF includes these dependencies statically. Their source archives
are pinned and integrity-checked in `packaging/core/Dockerfile`.

| Component | Version | Licence | Source |
| --- | --- | --- | --- |
| curl | 8.24.0 | curl licence | https://curl.se/ |
| OpenSSL | 3.5.10 LTS | Apache-2.0 | https://www.openssl.org/ |
| SQLite | 3.55.0 | Public domain | https://www.sqlite.org/ |
| CUDA runtime | 12.4.1 | NVIDIA CUDA Toolkit EULA | https://developer.nvidia.com/cuda-toolkit |

The executable remains dynamically linked to the host glibc ABI and uses the
installed NVIDIA kernel driver when CUDA hardware is available. TLS certificate
validation uses the host CA bundle at `/etc/ssl/certs/ca-certificates.crt`.
