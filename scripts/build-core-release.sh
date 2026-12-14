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

    docker buildx build \
        --platform linux/amd64 \
        --file packaging/core/Dockerfile \
        --target artifact \
        --output "type=local,dest=$output_directory" \
        .
    (cd "$output_directory" && sha256sum --check SHA256SUMS)

    # Bind later hardware-qualification evidence to the exact source used for
    # this artifact. Source archives can supply the revision explicitly; Git
    # checkouts use the checked-out commit rather than a branch name.
    local source_revision=${KEYSEARCHER_SOURCE_REVISION:-}
    if [[ -z "$source_revision" ]]; then
        source_revision=$(git rev-parse HEAD)
    fi
    if [[ ! "$source_revision" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ ]]; then
        echo "invalid source revision: $source_revision" >&2
        return 2
    fi
    printf '%s\n' "$source_revision" > "$output_directory/SOURCE_REVISION"
    printf '%s\n' 'core-linux-x86_64' > "$output_directory/RELEASE_PROFILE"

    # FPGA programming images are release inputs rather than products of the
    # client container build. Keep all qualified images and their operator
    # notes beside the executable, then independently verify the copied bytes.
    mkdir -p "$output_directory/fpga/bitstreams"
    cp fpga/bitstreams/README.md \
       fpga/bitstreams/cmd05_fibre_ctrl360_quad_protocol_v2_telemetry_00020007.bit \
       fpga/bitstreams/cmd05_fibre_ctrl360_quad_protocol_v2_00020006.bit \
       fpga/bitstreams/cmd05_fibre_ctrl320_quad_protocol_v2_00020004.bit \
       fpga/bitstreams/cmd05_fibre_ctrl448_protocol_v2_00020002.bit \
       "$output_directory/fpga/bitstreams/"
    (
        cd "$output_directory/fpga/bitstreams"
        sha256sum *.bit > SHA256SUMS
        sha256sum --check SHA256SUMS
    )

    (
        cd "$output_directory"
        sha256sum keysearcher-linux-x86_64 SOURCE_REVISION RELEASE_PROFILE \
            > SHA256SUMS
        sha256sum --check SHA256SUMS
    )
}

main "$@"
