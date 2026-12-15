#!/usr/bin/env bash
# Build the AMD and Intel providers in pinned SDK containers, then assemble
# them with an already-built core worker. Named provider and assembly modes let
# CI run the independent SDK builds on separate workers; the default mode
# preserves the convenient complete local build without requiring host SDKs.
set -euo pipefail

build_temporary_directory=

cleanup() {
    if [[ -n "$build_temporary_directory" ]]; then
        rm -rf -- "$build_temporary_directory"
    fi
}

usage() {
    cat >&2 <<EOF
usage: $0 [OUTPUT-DIRECTORY [CORE-ARTIFACT-DIRECTORY]]
       $0 --provider {hip|sycl} OUTPUT-DIRECTORY
       $0 --assemble OUTPUT-DIRECTORY CORE-DIRECTORY HIP-DIRECTORY SYCL-DIRECTORY
       $0 --assemble-amd OUTPUT-DIRECTORY CORE-DIRECTORY HIP-DIRECTORY
EOF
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

resolve_source_revision() {
    local revision=${KEYSEARCHER_SOURCE_REVISION:-}
    if [[ -z "$revision" ]]; then
        revision=$(git rev-parse HEAD)
    fi
    if [[ ! "$revision" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]]; then
        echo "invalid source revision: $revision" >&2
        return 2
    fi
    printf '%s\n' "$revision"
}

resolve_version() {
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
    printf '%s\n' "$version"
}

build_provider() {
    local provider=$1
    local destination=$2
    local source_revision=$3
    local dockerfile
    local cache_scope
    case "$provider" in
        hip)
            dockerfile=packaging/multigpu/Dockerfile.hip
            cache_scope=keysearcher-multigpu-hip
            ;;
        sycl)
            dockerfile=packaging/multigpu/Dockerfile.sycl
            cache_scope=keysearcher-multigpu-sycl
            ;;
        *)
            echo "unsupported MultiGPU provider: $provider" >&2
            return 2
            ;;
    esac
    require_empty_directory "$destination"
    local -a cache_arguments=()
    mapfile -t cache_arguments < <(docker_cache_arguments "$cache_scope")

    docker buildx build \
        --platform linux/amd64 \
        --file "$dockerfile" \
        --build-arg "KEYSEARCHER_SOURCE_REVISION=$source_revision" \
        --target artifact \
        "${cache_arguments[@]}" \
        --output "type=local,dest=$destination" \
        .
}

validate_input_artifact() {
    local directory=$1
    local description=$2
    local source_revision=$3
    local manifest=$4
    if [[ ! -f "$directory/SOURCE_REVISION" ]] ||
       [[ "$(<"$directory/SOURCE_REVISION")" != "$source_revision" ]]; then
        echo "$description does not match source revision $source_revision" >&2
        return 2
    fi
    (cd "$directory" && sha256sum --check "$manifest")
}

assemble_appimage() {
    local output_directory=$1
    local core_directory=$2
    local hip_directory=$3
    local sycl_directory=$4
    local source_revision=$5
    local version=$6
    local include_intel=${7:-1}
    require_empty_directory "$output_directory"
    validate_input_artifact \
        "$core_directory" "core artifact" "$source_revision" SHA256SUMS
    validate_input_artifact \
        "$hip_directory" "HIP artifact" "$source_revision" \
        ARTIFACT_MANIFEST.sha256
    if [[ "$include_intel" == 1 ]]; then
        validate_input_artifact \
            "$sycl_directory" "SYCL artifact" "$source_revision" \
            ARTIFACT_MANIFEST.sha256
    fi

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
        --build-arg "KEYSEARCHER_INCLUDE_INTEL=$include_intel" \
        --target artifact \
        "${cache_arguments[@]}" \
        --output "type=local,dest=$output_directory" \
        .
    local checksum_file=SHA256SUMS
    if [[ "$include_intel" == 0 ]]; then
        checksum_file=keysearcher-amd-cuda-SHA256SUMS
    fi
    (cd "$output_directory" && sha256sum --check "$checksum_file")
}

assemble_amd_appimage() {
    local output_directory=$1
    local core_directory=$2
    local hip_directory=$3
    local source_revision=$4
    local version=$5
    build_temporary_directory=$(mktemp -d)
    trap cleanup EXIT
    local empty_sycl_directory="$build_temporary_directory/empty-sycl"
    mkdir -p "$empty_sycl_directory"
    assemble_appimage \
        "$output_directory" "$core_directory" "$hip_directory" \
        "$empty_sycl_directory" "$source_revision" "$version" 0
}

build_complete_appimage() {
    local output_directory=$1
    local supplied_core=$2
    local source_revision=$3
    local version=$4
    build_temporary_directory=$(mktemp -d)
    trap cleanup EXIT

    local core_directory=$supplied_core
    if [[ -z "$core_directory" ]]; then
        core_directory="$build_temporary_directory/core"
        KEYSEARCHER_SOURCE_REVISION="$source_revision" \
        KEYSEARCHER_VERSION="$version" \
            ./scripts/build-core-release.sh "$core_directory"
    fi
    local hip_directory="$build_temporary_directory/hip"
    local sycl_directory="$build_temporary_directory/sycl"
    build_provider hip "$hip_directory" "$source_revision"
    build_provider sycl "$sycl_directory" "$source_revision"
    assemble_appimage \
        "$output_directory" "$core_directory" "$hip_directory" \
        "$sycl_directory" "$source_revision" "$version"
}

main() {
    local source_revision
    source_revision=$(resolve_source_revision)
    case "${1:-}" in
        --provider)
            if [[ $# -ne 3 ]]; then
                usage
                return 2
            fi
            build_provider "$2" "$3" "$source_revision"
            ;;
        --assemble)
            if [[ $# -ne 5 ]]; then
                usage
                return 2
            fi
            local version
            version=$(resolve_version)
            assemble_appimage \
                "$2" "$3" "$4" "$5" "$source_revision" "$version"
            ;;
        --assemble-amd)
            if [[ $# -ne 4 ]]; then
                usage
                return 2
            fi
            local version
            version=$(resolve_version)
            assemble_amd_appimage \
                "$2" "$3" "$4" "$source_revision" "$version"
            ;;
        *)
            if [[ $# -gt 2 ]]; then
                usage
                return 2
            fi
            local version
            version=$(resolve_version)
            build_complete_appimage \
                "${1:-dist/multigpu}" "${2:-}" "$source_revision" "$version"
            ;;
    esac
}

main "$@"
