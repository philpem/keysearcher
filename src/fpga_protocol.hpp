/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side representation of the CMD05 FPGA UART protocol version 2. This
 * module owns byte framing, little-endian field encoding and CRC validation;
 * serial-port lifetime, retry policy and key recovery remain in the backend.
 */
#ifndef KEYSEARCHER_FPGA_PROTOCOL_HPP
#define KEYSEARCHER_FPGA_PROTOCOL_HPP

#include <keysearcher/cmd05.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace keysearcher::fpga_protocol {

inline constexpr std::uint8_t kProtocolVersion = 2U;
inline constexpr std::size_t kMaximumTileCount = 8U;
inline constexpr std::uint16_t kLanesPerTile = 64U;
inline constexpr std::uint32_t kRequiredFeatures = 0x1FU;
inline constexpr std::size_t kInformationResponseSize = 25U;
inline constexpr std::size_t kSearchResponseSize = 22U;

struct DeviceInformation {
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
    std::uint64_t execution_cycles;
    std::uint16_t status;
};

std::uint16_t crc16(const std::uint8_t* data, std::size_t size);

std::vector<std::uint8_t> make_information_request();

// Groups occupy tiles zero through groups.size()-1. The request contains one
// descriptor for every physical tile reported by the information response;
// unused descriptors are zero and excluded by the active mask. The target byte
// order is the canonical eight-byte CMD05 output order used by the verifier.
std::vector<std::uint8_t> make_search_request(
    const std::vector<std::uint64_t>& groups, std::size_t tile_count,
    std::uint32_t sequence,
    const cmd05::Output& target);

DeviceInformation parse_information_response(
    const std::vector<std::uint8_t>& frame);
SearchResponse parse_search_response(const std::vector<std::uint8_t>& frame);

}  // namespace keysearcher::fpga_protocol

#endif
