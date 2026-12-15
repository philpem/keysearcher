#!/usr/bin/env bash
# Build the AMD and Intel providers in pinned SDK containers, then assemble
# them with an already-built core worker. No GPU SDK is required on the host.
set -euo pipefail

build_temporary_directory=

cleanup() {
    if [[ -n "$build_temporary_directory" ]]; then
        rm -rf -- "$build_temporary_directory"
    fi
}

usage() {
    echo "usage: $0 [OUTPUT-DIRECTORY [CORE-ARTIFACT-DIRECTORY]]" >&2
}

require_empty_directory() {
    local directory=$1
    if [[ -e "$directory" && ! -d "$directory" ]]; then
        echo "output path exists and is not a directory: $directory" >&2
        return 2
    fi
    if [[ -d "$directory" ]] &&
       [[ -n "$(find "$directory" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "output directory is not empty: $directory" >&2
        return 2
    fi
    mkdir -p "$directory"
}

docker_cache_arguments() {
    local scope=$1
    if [[ "${GITHUB_ACTIONS:-}" == "true" ]]; then
        printf '%s\n' \
            "--cache-from=type=gha,scope=$scope" \
            "--cache-to=type=gha,mode=max,scope=$scope"
    fi
}

build_context() {
    local dockerfile=$1
    local scope=$2
    local destination=$3
    local source_revision=$4
    local -a cache_arguments=()
    mapfile -t cache_arguments < <(docker_cache_arguments "$scope")

    docker buildx build \
        --platform linux/amd64 \
        --file "$dockerfile" \
        --build-arg "KEYSEARCHER_SOURCE_REVISION=$source_revision" \
        --target artifact \
        "${cache_arguments[@]}" \
        --output "type=local,dest=$destination" \
        .
}

main() {
    if [[ $# -gt 2 ]]; then
        usage
        return 2
    fi

    local output_directory=${1:-dist/multigpu}
    local supplied_core=${2:-}
    require_empty_directory "$output_directory"

    local source_revision=${KEYSEARCHER_SOURCE_REVISION:-}
    if [[ -z "$source_revision" ]]; then
        source_revision=$(git rev-parse HEAD)
    fi
    if [[ ! "$source_revision" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]]; then
        echo "invalid source revision: $source_revision" >&2
        return 2
    fi

    local version=${KEYSEARCHER_VERSION:-}
    if [[ -z "$version" ]]; then
        version=$(sed -nE \
            's/^project\(keysearcher VERSION ([0-9]+\.[0-9]+\.[0-9]+).*$/\1/p' \
            CMakeLists.txt)
    fi
    if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
        echo "invalid release version: $version" >&2
        return 2
    fi

    build_temporary_directory=$(mktemp -d)
    trap cleanup EXIT
    local core_directory=$supplied_core
    if [[ -z "$core_directory" ]]; then
        core_directory="$build_temporary_directory/core"
        KEYSEARCHER_SOURCE_REVISION="$source_revision" \
        KEYSEARCHER_VERSION="$version" \
            ./scripts/build-core-release.sh "$core_directory"
    fi
    if [[ ! -f "$core_directory/SOURCE_REVISION" ]] ||
       [[ "$(<"$core_directory/SOURCE_REVISION")" != "$source_revision" ]]; then
        echo "core artifact does not match source revision $source_revision" >&2
        return 2
    fi
    (cd "$core_directory" && sha256sum --check SHA256SUMS)

    local hip_directory="$build_temporary_directory/hip"
    local sycl_directory="$build_temporary_directory/sycl"
    build_context packaging/multigpu/Dockerfile.hip \
        keysearcher-multigpu-hip "$hip_directory" "$source_revision"
    build_context packaging/multigpu/Dockerfile.sycl \
        keysearcher-multigpu-sycl "$sycl_directory" "$source_revision"

    local -a cache_arguments=()
    mapfile -t cache_arguments < <(
        docker_cache_arguments keysearcher-multigpu-assembly
    )
    docker buildx build \
        --platform linux/amd64 \
        --file packaging/multigpu/Dockerfile.appimage \
        --build-context "core=$core_directory" \
        --build-context "hip=$hip_directory" \
        --build-context "sycl=$sycl_directory" \
        --build-arg "KEYSEARCHER_SOURCE_REVISION=$source_revision" \
        --build-arg "KEYSEARCHER_VERSION=$version" \
        --target artifact \
        "${cache_arguments[@]}" \
        --output "type=local,dest=$output_directory" \
        .
    (cd "$output_directory" && sha256sum --check SHA256SUMS)
}

main "$@"
