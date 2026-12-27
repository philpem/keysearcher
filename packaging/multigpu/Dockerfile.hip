# syntax=docker/dockerfile:1.7
# Build the AMD provider and its private runtime closure without requiring ROCm
# on the developer host.
FROM rocm/dev-ubuntu-22.04:7.2.1@sha256:42851dac319afce41cf993e25f95005b7f2cd0a0f6abd32ad8f25cd876ec56df AS build

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
        --no-install-recommends binutils ca-certificates cmake curl g++ ninja-build patchelf \
        pax-utils python3 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /source
COPY include/ ./include/
COPY src/ ./src/
COPY tests/gpu_kernel_smoke.cpp tests/gpu_kernel_smoke.hpp ./tests/
COPY providers/hip/ ./providers/hip/
COPY packaging/multigpu/collect-runtime.py ./packaging/multigpu/collect-runtime.py
COPY packaging/multigpu/runtime_policy.py ./packaging/multigpu/runtime_policy.py

# Compile every expensive source with a stable placeholder identity. This layer
# depends on the pinned SDK, architecture list, flags, sources and headers, but
# not on the packaging commit which will be recorded in the following layer.
RUN cmake -S providers/hip -B /build -G Ninja \
        -DKEYSEARCHER_SOURCE_DIR=/source \
        -DKEYSEARCHER_HIP_BUILD_ID=source \
        -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /build --parallel

COPY packaging/multigpu/check-build-id-boundary.py ./packaging/multigpu/check-build-id-boundary.py
ARG KEYSEARCHER_SOURCE_REVISION
RUN test -n "${KEYSEARCHER_SOURCE_REVISION}" && \
    cmake -S providers/hip -B /build \
        -DKEYSEARCHER_HIP_BUILD_ID="${KEYSEARCHER_SOURCE_REVISION}" && \
    python3 packaging/multigpu/check-build-id-boundary.py \
        /build/compile_commands.json "${KEYSEARCHER_SOURCE_REVISION}" \
        build_identity.cpp && \
    cmake --build /build --parallel && \
    ctest --test-dir /build --output-on-failure && \
    python3 providers/hip/check_provider_elf.py \
        /build/libkeysearcher_gpu_hip.so

# libamdhip opens COMGR by SONAME while creating a device, so it is invisible
# to ELF dependency traversal. Name it as an additional closure root and keep
# its licence beside the other packaged AMD runtime components.
RUN install -d /release/amd /release/licenses && \
    install -m 0644 /build/libkeysearcher_gpu_hip.so \
        /release/libkeysearcher_gpu_hip.so && \
    python3 packaging/multigpu/collect-runtime.py \
        /build/libkeysearcher_gpu_hip.so /release/amd \
        --include /opt/rocm/lib/libamd_comgr.so.3 && \
    curl --fail --location --show-error --silent \
        https://raw.githubusercontent.com/ROCm/hip/rocm-7.2.1/LICENSE.md \
        -o /release/licenses/AMD-HIP-MIT.txt && \
    echo 'b185aaa652b0bf066c37a0d6314ce4bf4521e4a3c9bf46edd2f6a777ac522223  /release/licenses/AMD-HIP-MIT.txt' \
        | sha256sum --check --strict && \
    curl --fail --location --show-error --silent \
        https://raw.githubusercontent.com/ROCm/ROCR-Runtime/rocm-7.2.1/LICENSE.txt \
        -o /release/licenses/AMD-ROCr-NCSA.txt && \
    echo 'ffa5a77ce21419e276bd9068faec94333128e49e1c95426d9c1d35435e8fe835  /release/licenses/AMD-ROCr-NCSA.txt' \
        | sha256sum --check --strict && \
    install -m 0644 /opt/rocm/share/doc/amd_comgr/LICENSE.txt \
        /release/licenses/AMD-COMGR-Apache-2.0-with-LLVM-exception.txt && \
    echo '6ad4983498652cb8c73c70a705a0d9175c5e3ff5db93c799d8e09557a04af140  /release/licenses/AMD-COMGR-Apache-2.0-with-LLVM-exception.txt' \
        | sha256sum --check --strict && \
    install -m 0644 /usr/share/doc/libdrm2/copyright \
        /release/licenses/libdrm2-copyright.txt && \
    install -m 0644 /usr/share/doc/libdrm-amdgpu1/copyright \
        /release/licenses/libdrm-amdgpu1-copyright.txt && \
    install -m 0644 /usr/share/doc/libelf1/copyright \
        /release/licenses/libelf1-copyright.txt && \
    install -m 0644 /usr/share/doc/libnuma1/copyright \
        /release/licenses/libnuma1-copyright.txt && \
    install -m 0644 /usr/share/doc/zlib1g/copyright \
        /release/licenses/zlib1g-copyright.txt && \
    install -m 0644 /usr/share/doc/libzstd1/copyright \
        /release/licenses/libzstd1-copyright.txt && \
    install -m 0644 /usr/share/doc/libstdc++6/copyright \
        /release/licenses/libstdc++6-copyright.txt && \
    install -m 0644 /usr/share/doc/libgcc-s1/copyright \
        /release/licenses/libgcc-s1-copyright.txt && \
    printf '%s\n' "${KEYSEARCHER_SOURCE_REVISION}" > /release/SOURCE_REVISION && \
    cd /release && \
    find . -type f ! -name ARTIFACT_MANIFEST.sha256 -print0 \
        | sort -z | xargs -0 sha256sum > ARTIFACT_MANIFEST.sha256

FROM scratch AS artifact
COPY --from=build /release/ /
