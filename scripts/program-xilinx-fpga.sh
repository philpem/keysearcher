#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Program one Xilinx Platform Cable USB II from the pinned ISE container.
# USB bus and device numbers are discovered at execution time because Linux
# may assign different numbers after every boot.  An optional USB serial
# selects one cable when a host has several identical programmers.
set -euo pipefail

readonly ISE_IMAGE_REPOSITORY="registry.philpem.me.uk/docker/ise-14.7"
readonly ISE_IMAGE_DIGEST="3dcce990d58d6b3425df412aaf4e7d81d76681798bc88093a58c16f5637b2349"
readonly DEFAULT_ISE_IMAGE="$ISE_IMAGE_REPOSITORY@sha256:$ISE_IMAGE_DIGEST"
readonly XILINX_VENDOR_ID="03fd"
readonly PLATFORM_CABLE_PRODUCT_ID="0008"
PROGRAM_WORK_DIRECTORY=""

cleanup() {
    # This directory contains only the generated iMPACT command file. Keeping
    # it in the host-visible runtime directory lets the Docker daemon mount it.
    if [[ -n "$PROGRAM_WORK_DIRECTORY" && -d "$PROGRAM_WORK_DIRECTORY" ]]; then
        rm -rf -- "$PROGRAM_WORK_DIRECTORY"
    fi
}

trap cleanup EXIT

usage() {
    echo "usage: $0 BITFILE SHA256 [ISE-CONTAINER-IMAGE]" >&2
}

read_usb_attribute() {
    local device_directory=$1
    local attribute=$2
    local value

    [[ -r "$device_directory/$attribute" ]] || return 1
    IFS= read -r value < "$device_directory/$attribute"
    printf '%s' "$value"
}

find_platform_cable() {
    local sysfs_root=$1
    local device_root=$2
    local required_serial=$3
    local -a matches=()
    local device_directory vendor product serial bus_number device_number

    for device_directory in "$sysfs_root"/*; do
        [[ -d "$device_directory" ]] || continue
        vendor=$(read_usb_attribute "$device_directory" idVendor || true)
        product=$(read_usb_attribute "$device_directory" idProduct || true)
        [[ "$vendor" == "$XILINX_VENDOR_ID" ]] || continue
        [[ "$product" == "$PLATFORM_CABLE_PRODUCT_ID" ]] || continue

        serial=$(read_usb_attribute "$device_directory" serial || true)
        if [[ -n "$required_serial" && "$serial" != "$required_serial" ]]; then
            continue
        fi
        bus_number=$(read_usb_attribute "$device_directory" busnum || true)
        device_number=$(read_usb_attribute "$device_directory" devnum || true)
        if [[ ! "$bus_number" =~ ^[0-9]+$ || ! "$device_number" =~ ^[0-9]+$ ]]; then
            echo "Xilinx cable has invalid USB bus or device metadata: $device_directory" >&2
            return 1
        fi
        matches+=("$(printf '%s/%03d/%03d' "$device_root" \
            "$((10#$bus_number))" "$((10#$device_number))")")
    done

    if [[ ${#matches[@]} -eq 0 ]]; then
        echo "no Xilinx Platform Cable USB II found" >&2
        return 1
    fi
    if [[ ${#matches[@]} -ne 1 ]]; then
        echo "more than one Xilinx Platform Cable USB II found;" \
            "set KEYSEARCHER_XILINX_USB_SERIAL" >&2
        return 1
    fi
    if [[ ! -e "${matches[0]}" ]]; then
        echo "Xilinx cable device does not exist: ${matches[0]}" >&2
        return 1
    fi
    printf '%s\n' "${matches[0]}"
}

main() {
    if [[ $# -lt 2 || $# -gt 3 ]]; then
        usage
        return 2
    fi

    local bitfile=$1
    local expected_sha256=${2,,}
    local container_image=${3:-$DEFAULT_ISE_IMAGE}
    if [[ ! -f "$bitfile" || ! -r "$bitfile" ]]; then
        echo "FPGA bitfile is not a readable regular file: $bitfile" >&2
        return 2
    fi
    if [[ ! "$expected_sha256" =~ ^[0-9a-f]{64}$ ]]; then
        echo "expected SHA-256 must contain exactly 64 hexadecimal characters" >&2
        return 2
    fi
    bitfile=$(readlink -f -- "$bitfile")
    if ! printf '%s  %s\n' "$expected_sha256" "$bitfile" | \
        sha256sum --check --strict; then
        echo "FPGA bitfile SHA-256 mismatch: $bitfile" >&2
        return 1
    fi

    local sysfs_root=${KEYSEARCHER_SYSFS_USB_ROOT:-/sys/bus/usb/devices}
    local device_root=${KEYSEARCHER_USB_DEVICE_ROOT:-/dev/bus/usb}
    local required_serial=${KEYSEARCHER_XILINX_USB_SERIAL:-}
    local usb_device
    usb_device=$(find_platform_cable "$sysfs_root" "$device_root" "$required_serial")

    local runtime_directory=${KEYSEARCHER_RUNTIME_DIRECTORY:-${TMPDIR:-/tmp}}
    if [[ ! -d "$runtime_directory" || ! -w "$runtime_directory" ]]; then
        echo "programmer runtime directory is not writable: $runtime_directory" >&2
        return 1
    fi
    PROGRAM_WORK_DIRECTORY=$(mktemp -d "$runtime_directory/program.XXXXXX")
    cat > "$PROGRAM_WORK_DIRECTORY/program.cmd" <<'EOF'
setMode -bscan
setCable -port auto
identify
assignFile -p 1 -file /work/image.bit
program -p 1
quit
EOF

    local docker_command=${KEYSEARCHER_DOCKER:-docker}
    local lock_file=${KEYSEARCHER_PROGRAMMER_LOCK:-/run/lock/keysearcher-xilinx-program.lock}
    local result=0
    (
        # iMPACT's legacy cable stack is process-global in practice. File
        # descriptor 9 serializes independently named systemd instances.
        flock --exclusive 9
        "$docker_command" run --rm \
            --network none \
            --read-only \
            --cap-drop ALL \
            --security-opt no-new-privileges \
            --device "$usb_device:$usb_device" \
            --mount "type=bind,src=$bitfile,dst=/work/image.bit,readonly" \
            --mount "type=bind,src=$PROGRAM_WORK_DIRECTORY/program.cmd,dst=/work/program.cmd,readonly" \
            --tmpfs /tmp:rw,nosuid,nodev,size=64m \
            --env HOME=/tmp \
            --entrypoint /bin/bash \
            "$container_image" -lc \
            'source /opt/Xilinx/14.7/ISE_DS/settings64.sh >/dev/null 2>&1; exec impact -batch /work/program.cmd'
    ) 9>"$lock_file" || result=$?
    return "$result"
}

main "$@"
