# syntax=docker/dockerfile:1.7
#
# Reproducible core worker build. The CUDA image is pinned to its amd64 digest;
# network dependency archives are independently pinned and verified before use.
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04@sha256:5645fec64549cc35930eee9d85aafd2b0006c0c3f22632be5a1d85e2604e9749 AS toolchain

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install --yes --no-install-recommends \
        ca-certificates cmake curl ninja-build perl python3 unzip && \
    rm -rf /var/lib/apt/lists/*

ENV SOURCE_DATE_EPOCH=1797120000
ENV STATIC_PREFIX=/opt/keysearcher-static

# Build dependency sources in an intermediate stage. The following
# `dependency-cache` stage copies only installed libraries and licences into a
# scratch image. This avoids duplicating the large CUDA base image in CI cache.
FROM toolchain AS dependency-build
WORKDIR /tmp/dependencies

ARG OPENSSL_VERSION=3.5.10
ARG OPENSSL_SHA256=809c73022dfbda5dc7c6c6908cb838d59cbbace61c02f4e6b5cbf0b3c456ca03
RUN curl --fail --location --show-error --silent \
        --output openssl.tar.gz \
        "https://github.com/openssl/openssl/releases/download/openssl-${OPENSSL_VERSION}/openssl-${OPENSSL_VERSION}.tar.gz" && \
    echo "${OPENSSL_SHA256}  openssl.tar.gz" | sha256sum --check --strict && \
    tar -xzf openssl.tar.gz && \
    cd "openssl-${OPENSSL_VERSION}" && \
    ./Configure linux-x86_64 no-shared no-tests \
        --prefix="${STATIC_PREFIX}" --libdir=lib && \
    make -j"$(nproc)" && make install_sw

ARG CURL_VERSION=8.24.0
ARG CURL_TAG=curl-8_24_0
ARG CURL_SHA256=fc2186817a3966cc99567da5d7284bcd5ed0538d654a634f666ebeeeebe4b174
RUN curl --fail --location --show-error --silent \
        --output curl.tar.xz \
        "https://github.com/curl/curl/releases/download/${CURL_TAG}/curl-${CURL_VERSION}.tar.xz" && \
    echo "${CURL_SHA256}  curl.tar.xz" | sha256sum --check --strict && \
    tar -xJf curl.tar.xz && \
    cmake -S "curl-${CURL_VERSION}" -B curl-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${STATIC_PREFIX}" \
        -DCMAKE_PREFIX_PATH="${STATIC_PREFIX}" \
        -DBUILD_CURL_EXE=OFF -DBUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF \
        -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF \
        -DCURL_DISABLE_DICT=ON -DCURL_DISABLE_FILE=ON \
        -DCURL_DISABLE_FTP=ON -DCURL_DISABLE_GOPHER=ON \
        -DCURL_DISABLE_IMAP=ON -DCURL_DISABLE_IPFS=ON \
        -DCURL_DISABLE_LDAP=ON -DCURL_DISABLE_LDAPS=ON \
        -DCURL_DISABLE_MQTT=ON -DCURL_DISABLE_POP3=ON \
        -DCURL_DISABLE_RTSP=ON -DCURL_DISABLE_SMTP=ON \
        -DCURL_DISABLE_TELNET=ON -DCURL_DISABLE_TFTP=ON \
        -DCURL_DISABLE_WEBSOCKETS=ON \
        -DCURL_USE_OPENSSL=ON -DOPENSSL_USE_STATIC_LIBS=ON \
        -DCURL_ZLIB=OFF -DCURL_BROTLI=OFF -DCURL_ZSTD=OFF \
        -DUSE_LIBIDN2=OFF -DCURL_USE_LIBPSL=OFF -DUSE_NGHTTP2=OFF && \
    cmake --build curl-build --parallel && cmake --install curl-build && \
    python3 -c 'import subprocess, sys; actual=set(subprocess.check_output([sys.argv[1], "--protocols"], text=True).split()); expected={"HTTP", "HTTPS"}; sys.exit(0 if actual == expected else f"unexpected curl protocols: {sorted(actual)}")' \
        "${STATIC_PREFIX}/bin/curl-config"

ARG SQLITE_VERSION=3550000
ARG SQLITE_SHA3_256=d1ae05ff834bde94ce8d795034d3727ea12fae09711b96703539ba580b824214
RUN curl --fail --location --show-error --silent \
        --output sqlite.zip \
        "https://www.sqlite.org/2026/sqlite-amalgamation-${SQLITE_VERSION}.zip" && \
    python3 -c 'import hashlib, pathlib, sys; p=pathlib.Path("sqlite.zip"); actual=hashlib.sha3_256(p.read_bytes()).hexdigest(); sys.exit(0 if actual == sys.argv[1] else f"SQLite SHA3-256 mismatch: {actual}")' \
        "${SQLITE_SHA3_256}" && \
    unzip -q sqlite.zip && \
    install -d "${STATIC_PREFIX}/include" "${STATIC_PREFIX}/lib" && \
    install -m 0644 "sqlite-amalgamation-${SQLITE_VERSION}/sqlite3.h" \
        "${STATIC_PREFIX}/include/sqlite3.h" && \
    gcc -O2 -DNDEBUG -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION \
        -c "sqlite-amalgamation-${SQLITE_VERSION}/sqlite3.c" -o sqlite3.o && \
    ar rcs "${STATIC_PREFIX}/lib/libsqlite3.a" sqlite3.o

RUN install -d /opt/keysearcher-dependency-licenses && \
    install -m 0644 "curl-${CURL_VERSION}/COPYING" \
        /opt/keysearcher-dependency-licenses/curl.txt && \
    install -m 0644 "openssl-${OPENSSL_VERSION}/LICENSE.txt" \
        /opt/keysearcher-dependency-licenses/openssl-Apache-2.0.txt

FROM scratch AS dependency-cache
COPY --from=dependency-build /opt/keysearcher-static/ /opt/keysearcher-static/
COPY --from=dependency-build /opt/keysearcher-dependency-licenses/ \
    /opt/keysearcher-dependency-licenses/

FROM toolchain AS build
COPY --from=dependency-cache /opt/keysearcher-static/ /opt/keysearcher-static/
COPY --from=dependency-cache /opt/keysearcher-dependency-licenses/ \
    /opt/keysearcher-dependency-licenses/
WORKDIR /source
COPY . .
RUN cmake -S . -B /build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="${STATIC_PREFIX}" \
        -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -ffile-prefix-map=/source=." \
        -DKEYSEARCHER_BUILD_WORKER=ON \
        -DKEYSEARCHER_BUILD_CUDA=ON \
        -DKEYSEARCHER_BUILD_FPGA=ON \
        -DKEYSEARCHER_STATIC_RUNTIME_DEPS=ON \
        -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON \
        -DCMAKE_CUDA_ARCHITECTURES="75;86;89" \
        -DCMAKE_CUDA_RUNTIME_LIBRARY=Static \
        -DCURL_DIR="${STATIC_PREFIX}/lib/cmake/CURL" \
        -DOPENSSL_ROOT_DIR="${STATIC_PREFIX}" \
        -DOPENSSL_USE_STATIC_LIBS=ON \
        -DSQLite3_INCLUDE_DIR="${STATIC_PREFIX}/include" \
        -DSQLite3_LIBRARY="${STATIC_PREFIX}/lib/libsqlite3.a" && \
    cmake --build /build --parallel && \
    ctest --test-dir /build --output-on-failure

RUN install -d /release/licenses && \
    install -m 0755 /build/keysearcher_worker \
        /release/keysearcher-linux-x86_64 && \
    strip --strip-unneeded /release/keysearcher-linux-x86_64 && \
    python3 scripts/check-elf-dependencies.py \
        /release/keysearcher-linux-x86_64 packaging/core/elf-needed.allow && \
    env -u LD_LIBRARY_PATH -u LD_PRELOAD \
        /release/keysearcher-linux-x86_64 --list-devices && \
    install -m 0644 LICENSE /release/licenses/keysearcher-GPL-3.0-or-later.txt && \
    install -m 0644 /opt/keysearcher-dependency-licenses/curl.txt \
        /release/licenses/curl.txt && \
    install -m 0644 \
        /opt/keysearcher-dependency-licenses/openssl-Apache-2.0.txt \
        /release/licenses/openssl-Apache-2.0.txt && \
    install -m 0644 /usr/share/doc/cuda-cudart-12-4/copyright \
        /release/licenses/NVIDIA-CUDA-runtime.txt && \
    install -m 0644 packaging/core/THIRD_PARTY.md /release/THIRD_PARTY.md && \
    python3 packaging/core/generate-sbom.py \
        /release/keysearcher-linux-x86_64 /release/keysearcher-core.spdx.json \
        --version "$(cat /build/keysearcher-version.txt)" && \
    cd /release && sha256sum keysearcher-linux-x86_64 > SHA256SUMS

FROM scratch AS artifact
COPY --from=build /release/ /
