/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side representation of CMD05 FPGA UART protocols 2 and 3. This module
 * owns byte framing, version-dependent response sizing, little-endian field
 * encoding and CRC validation; serial-port lifetime, retry policy and key
 * recovery remain in the backend.
 */
#ifndef KEYSEARCHER_FPGA_PROTOCOL_HPP
#define KEYSEARCHER_FPGA_PROTOCOL_HPP

#include <keysearcher/cmd05.hpp>
#include <keysearcher/fpga_backend.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace keysearcher::fpga_protocol {

inline constexpr std::uint8_t kProtocolVersion2 = 2U;
inline constexpr std::uint8_t kProtocolVersion3 = 3U;
inline constexpr std::size_t kMaximumTileCount = kMaximumFpgaTileCount;
inline constexpr std::uint32_t kBaseRequiredFeatures = 0x1FU;
inline constexpr std::uint32_t kTelemetryFeature = 0x20U;
inline constexpr std::uint32_t kMatchBatchFeature = 0x40U;
inline constexpr std::size_t kInformationResponseSize = 25U;
inline constexpr std::size_t kVersion2SearchResponseSize = 22U;
inline constexpr std::size_t kTelemetryResponseSize = 18U;

struct DeviceInformation {
    std::uint8_t protocol_version;
    std::uint32_t build_id;
    std::uint8_t tile_count;
    std::uint16_t lane_count;
    std::uint32_t slow_clock_hz;
    std::uint32_t fast_clock_hz;
    std::uint32_t features;
};

struct SearchResponse {
    std::uint32_t sequence;
    std::uint8_t active_mask;
    std::uint8_t match_bitmap;
    std::uint8_t overflow_bitmap;
    std::vector<std::uint32_t> match_batch_bases;
    std::uint64_t execution_cycles;
    std::uint16_t status;
};

struct VerificationInterval {
    std::size_t tile;
    std::uint64_t group;
    std::uint32_t first_ordinal;
    std::uint32_t candidate_count;
    bool exhaustive;
};

// Raw Virtex-6 System Monitor registers are retained so diagnostics can show
// the exact wire values as well as advisory engineering-unit conversions.
struct TelemetrySnapshot {
    std::uint8_t status;
    std::uint16_t temperature_raw;
    std::uint16_t vccint_raw;
    std::uint16_t vccaux_raw;
    std::uint32_t sample_counter;
};

std::uint16_t crc16(const std::uint8_t* data, std::size_t size);

bool is_supported_version(std::uint8_t protocol_version) noexcept;
std::size_t response_size(std::uint8_t protocol_version,
                          std::uint8_t response_type,
                          std::size_t tile_count = 0U);

std::vector<std::uint8_t> make_information_request(
    std::uint8_t protocol_version);
// The telemetry request is read-only and carries no payload or sequence state.
std::vector<std::uint8_t> make_telemetry_request(
    std::uint8_t protocol_version);

// Groups occupy tiles zero through groups.size()-1. The request contains one
// descriptor for every physical tile reported by the information response;
// unused descriptors are zero and excluded by the active mask. The target byte
// order is the canonical eight-byte CMD05 output order used by the verifier.
std::vector<std::uint8_t> make_search_request(
    const std::vector<std::uint64_t>& groups, std::size_t tile_count,
    std::uint32_t sequence, std::uint8_t protocol_version,
    const cmd05::Output& target);

DeviceInformation parse_information_response(
    const std::vector<std::uint8_t>& frame);
SearchResponse parse_search_response(const std::vector<std::uint8_t>& frame,
                                     std::size_t tile_count);
TelemetrySnapshot parse_telemetry_response(
    const std::vector<std::uint8_t>& frame);

// Validate all geometry-dependent result metadata and return the canonical CPU
// intervals needed to confirm each reported match. Protocol-v2 matches select
// complete fibres. Protocol-v3 overflow also selects a complete fibre; a normal
// v3 match selects one lane-sized batch clipped at the fibre boundary.
std::vector<VerificationInterval> verification_intervals(
    const std::vector<std::uint64_t>& groups,
    const DeviceInformation& information,
    const SearchResponse& response);

// Virtex-6 System Monitor values are left-aligned 10-bit ADC codes. These
// conversions follow the FPGA's XADC transfer functions and do not imply that
// a particular board's analogue readings have been calibrated.
double telemetry_temperature_celsius(std::uint16_t raw_value) noexcept;
double telemetry_supply_volts(std::uint16_t raw_value) noexcept;

}  // namespace keysearcher::fpga_protocol

#endif
