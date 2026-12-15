#!/usr/bin/env bash
# Build the canonical CPU + FPGA + NVIDIA worker without host SDKs. The output
# directory must be absent or empty so stale artefacts cannot enter a release.
set -euo pipefail

main() {
    if [[ $# -gt 1 ]]; then
        echo "usage: $0 [OUTPUT-DIRECTORY]" >&2
        return 2
    fi

    local output_directory=${1:-dist/core}
    if [[ -e "$output_directory" && ! -d "$output_directory" ]]; then
        echo "output path exists and is not a directory: $output_directory" >&2
        return 2
    fi
    if [[ -d "$output_directory" ]] &&
       [[ -n "$(find "$output_directory" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
        echo "output directory is not empty: $output_directory" >&2
        return 2
    fi
    mkdir -p "$output_directory"

    # The executable reports the same immutable revision recorded beside it.
    local source_revision=${KEYSEARCHER_SOURCE_REVISION:-}
    if [[ -z "$source_revision" ]]; then
        source_revision=$(git rev-parse HEAD)
    fi
    if [[ ! "$source_revision" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]]; then
        echo "invalid source revision: $source_revision" >&2
        return 2
    fi

    # Release workflows supply the tag-derived version. Local and continuous
    # integration builds default to the base version declared by CMake.
    local version=${KEYSEARCHER_VERSION:-}
    if [[ -z "$version" ]]; then
        version=$(sed -nE \
            's/^project\(keysearcher VERSION ([0-9]+\.[0-9]+\.[0-9]+).*$/\1/p' \
            CMakeLists.txt)
    fi
    if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z][0-9A-Za-z.-]*)?$ ]]; then
        echo "invalid release version: $version" >&2
        return 2
    fi

    local -a cache_arguments=()
    if [[ "${GITHUB_ACTIONS:-}" == "true" ]]; then
        cache_arguments=(
            --cache-from=type=gha,scope=keysearcher-core-linux
            --cache-to=type=gha,mode=max,scope=keysearcher-core-linux
        )
    fi

    docker buildx build \
        --platform linux/amd64 \
        --file packaging/core/Dockerfile \
        --build-arg "KEYSEARCHER_SOURCE_REVISION=$source_revision" \
        --build-arg "KEYSEARCHER_VERSION=$version" \
        --target artifact \
        "${cache_arguments[@]}" \
        --output "type=local,dest=$output_directory" \
        .
    (cd "$output_directory" && sha256sum --check SHA256SUMS)

    # Bind later hardware-qualification evidence to the exact source used for
    # this artifact. Source archives can supply the revision explicitly; Git
    # checkouts use the checked-out commit rather than a branch name.
    printf '%s\n' "$source_revision" > "$output_directory/SOURCE_REVISION"
    printf '%s\n' 'core-linux-x86_64' > "$output_directory/RELEASE_PROFILE"

    # FPGA programming images are release inputs rather than products of the
    # client container build. Keep the board-qualified protocol-v3 production
    # image and the corrected protocol-v2 fallback beside the executable.
    mkdir -p "$output_directory/fpga/bitstreams"
    cp fpga/bitstreams/README.md \
       fpga/bitstreams/CLIENT_HANDOVER_00020008.md \
       fpga/bitstreams/CLIENT_HANDOVER_0002000B.md \
       fpga/bitstreams/cmd05_fibre_ctrl360_quad_protocol_v2_telemetry_00020008.bit \
       fpga/bitstreams/cmd05_fibre_ctrl400_quad_protocol_v3_match_batch_0002000B.bit \
       "$output_directory/fpga/bitstreams/"
    (
        cd "$output_directory/fpga/bitstreams"
        sha256sum *.bit > SHA256SUMS
        sha256sum --check SHA256SUMS
    )

    # Deployment examples travel with the executable so a release engineer can
    # install a service without obtaining an independently changing checkout.
    mkdir -p "$output_directory/systemd"
    cp packaging/systemd/* "$output_directory/systemd/"
    cp scripts/program-xilinx-fpga.sh \
       "$output_directory/systemd/program-xilinx-fpga"
    chmod 0755 "$output_directory/systemd/program-xilinx-fpga"
    cp docs/linux-service.md "$output_directory/systemd/README.md"

    (
        cd "$output_directory"
        sha256sum keysearcher-linux-x86_64 SOURCE_REVISION RELEASE_PROFILE \
            systemd/* \
            > SHA256SUMS
        sha256sum --check SHA256SUMS
    )
}

main "$@"
