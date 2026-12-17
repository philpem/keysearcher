# SPDX-License-Identifier: GPL-3.0-or-later
#
# Focused IntelLLVM builder for hosted CI. Intel's complete oneAPI toolkit
# expands to more than 10 GB and includes unrelated profilers and numerical
# libraries. This image installs only the pinned DPC++ compiler package and the
# ordinary tools needed to build and inspect the provider.
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ARG DPCPP_VERSION=2026.2.1-990

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        binutils \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        gnupg \
        libze-dev \
        python3 \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL \
        https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
        -o /tmp/intel-oneapi-key.asc \
    && echo 'db932ba032a71f732dc415eef5f4f185fc7ae768487d7a357bc2772746b6c48c  /tmp/intel-oneapi-key.asc' \
        | sha256sum --check --strict \
    && gpg --show-keys --with-colons /tmp/intel-oneapi-key.asc \
        | grep -q '^fpr:::::::::E9BF0AFC46D6E8B7DA5882F1BAC6F0C353D04109:$' \
    && gpg --dearmor \
        -o /usr/share/keyrings/intel-oneapi-archive-keyring.gpg \
        /tmp/intel-oneapi-key.asc \
    && echo "deb [signed-by=/usr/share/keyrings/intel-oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
        > /etc/apt/sources.list.d/oneAPI.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        "intel-oneapi-dpcpp-cpp-2026.2=${DPCPP_VERSION}" \
    && rm -f /tmp/intel-oneapi-key.asc \
    && rm -rf /var/lib/apt/lists/*

# The production provider discovers only Intel Level Zero GPUs. Kernel smoke
# tests deliberately select this official CPU OpenCL runtime instead, allowing
# the same SYCL command groups to execute on hosted runners without GPU access.
# Pin every indirectly versioned runtime package: Intel's meta-package depends
# on minimum versions and would otherwise mix the pinned compiler with the
# newest repository runtime.
ARG OPENCL_RUNTIME_VERSION=2026.2.1-990
ARG TBB_RUNTIME_VERSION=2023.2.0-492
ARG TCM_RUNTIME_VERSION=1.6.0-178
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        "intel-oneapi-runtime-opencl=${OPENCL_RUNTIME_VERSION}" \
        "intel-oneapi-runtime-dpcpp-sycl-opencl-cpu=${OPENCL_RUNTIME_VERSION}" \
        "intel-oneapi-runtime-compilers=${OPENCL_RUNTIME_VERSION}" \
        "intel-oneapi-runtime-compilers-common=${OPENCL_RUNTIME_VERSION}" \
        "intel-oneapi-runtime-openmp=${OPENCL_RUNTIME_VERSION}" \
        "intel-oneapi-runtime-tbb=${TBB_RUNTIME_VERSION}" \
        "intel-oneapi-runtime-tcm=${TCM_RUNTIME_VERSION}" \
    && rm -rf /var/lib/apt/lists/*

ENV ONEAPI_ROOT=/opt/intel/oneapi
ENV PATH=/opt/intel/oneapi/compiler/2026.2/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/intel/oneapi/compiler/2026.2/lib
