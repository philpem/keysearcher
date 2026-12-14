/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Encoder and decoder for FPGA protocol-v2 and protocol-v3 frames. Search
 * request length is determined by the discovered tile count. Protocol v3 also
 * sizes search responses from that geometry and carries per-tile matching-batch
 * hints. Parsing rejects malformed framing and CRCs before fields reach backend
 * recovery policy.
 */
#include "fpga_protocol.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace keysearcher::fpga_protocol {
namespace {

constexpr std::uint8_t kRequestMagic = 0xA5U;
constexpr std::uint8_t kResponseMagic = 0x5AU;
constexpr std::uint8_t kInformationType = 0U;
constexpr std::uint8_t kSearchType = 1U;
constexpr std::uint8_t kTelemetryType = 2U;
constexpr std::size_t kSearchRequestPrefixSize = 16U;
constexpr std::size_t kDescriptorSize = 12U;
constexpr std::size_t kCrcSize = 2U;
constexpr std::size_t kVersion3SearchFixedSize = 23U;

void append_u16(std::vector<std::uint8_t>& output, std::uint16_t value)
{
    output.push_back(static_cast<std::uint8_t>(value));
    output.push_back(static_cast<std::uint8_t>(value >> 8U));
}

void append_u32(std::vector<std::uint8_t>& output, std::uint32_t value)
{
    for (unsigned shift = 0U; shift < 32U; shift += 8U) {
        output.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

std::uint16_t read_u16(const std::vector<std::uint8_t>& input,
                       std::size_t offset)
{
    return static_cast<std::uint16_t>(input.at(offset)) |
           static_cast<std::uint16_t>(
               static_cast<unsigned>(input.at(offset + 1U)) << 8U);
}

std::uint32_t read_u32(const std::vector<std::uint8_t>& input,
                       std::size_t offset)
{
    std::uint32_t result = 0U;
    for (unsigned byte = 0U; byte < 4U; ++byte) {
        result |= static_cast<std::uint32_t>(input.at(offset + byte)) <<
                  (byte * 8U);
    }
    return result;
}

std::uint32_t read_u24(const std::vector<std::uint8_t>& input,
                       std::size_t offset)
{
    return static_cast<std::uint32_t>(input.at(offset)) |
           (static_cast<std::uint32_t>(input.at(offset + 1U)) << 8U) |
           (static_cast<std::uint32_t>(input.at(offset + 2U)) << 16U);
}

std::uint64_t read_u64(const std::vector<std::uint8_t>& input,
                       std::size_t offset)
{
    std::uint64_t result = 0U;
    for (unsigned byte = 0U; byte < 8U; ++byte) {
        result |= static_cast<std::uint64_t>(input.at(offset + byte)) <<
                  (byte * 8U);
    }
    return result;
}

void append_crc(std::vector<std::uint8_t>& frame)
{
    append_u16(frame, crc16(frame.data(), frame.size()));
}

void validate_response(const std::vector<std::uint8_t>& frame,
                       std::size_t expected_size, std::uint8_t expected_type)
{
    if (frame.size() != expected_size) {
        throw std::invalid_argument("FPGA response has an invalid length");
    }
    if (frame[0] != kRequestMagic || frame[1] != kResponseMagic ||
        !is_supported_version(frame[2]) || frame[3] != expected_type) {
        throw std::invalid_argument("FPGA response has an invalid header");
    }
    const std::uint16_t expected_crc = read_u16(frame, frame.size() - 2U);
    const std::uint16_t actual_crc = crc16(frame.data(), frame.size() - 2U);
    if (actual_crc != expected_crc) {
        throw std::invalid_argument("FPGA response CRC does not match");
    }
}

}  // namespace

bool is_supported_version(std::uint8_t protocol_version) noexcept
{
    return protocol_version == kProtocolVersion2 ||
           protocol_version == kProtocolVersion3;
}

std::size_t response_size(std::uint8_t protocol_version,
                          std::uint8_t response_type,
                          std::size_t tile_count)
{
    if (!is_supported_version(protocol_version)) {
        throw std::invalid_argument("unsupported FPGA protocol version");
    }
    if (response_type == kInformationType) {
        return kInformationResponseSize;
    }
    if (response_type == kTelemetryType) {
        return kTelemetryResponseSize;
    }
    if (response_type != kSearchType) {
        throw std::invalid_argument("unknown FPGA response type");
    }
    if (protocol_version == kProtocolVersion2) {
        return kVersion2SearchResponseSize;
    }
    if (tile_count == 0U || tile_count > kMaximumTileCount) {
        throw std::invalid_argument(
            "protocol-v3 search response requires a valid tile count");
    }
    return kVersion3SearchFixedSize + tile_count * 3U;
}

std::uint16_t crc16(const std::uint8_t* data, std::size_t size)
{
    std::uint16_t crc = 0xFFFFU;
    for (std::size_t index = 0; index < size; ++index) {
        const unsigned input = static_cast<unsigned>(data[index]) << 8U;
        crc ^= static_cast<std::uint16_t>(input);
        for (unsigned bit = 0U; bit < 8U; ++bit) {
            crc = (crc & 0x8000U) != 0U
                      ? static_cast<std::uint16_t>(
                            (static_cast<unsigned>(crc) << 1U) ^ 0x1021U)
                      : static_cast<std::uint16_t>(
                            static_cast<unsigned>(crc) << 1U);
        }
    }
    return crc;
}

std::vector<std::uint8_t> make_information_request(
    std::uint8_t protocol_version)
{
    if (!is_supported_version(protocol_version)) {
        throw std::invalid_argument("unsupported FPGA protocol version");
    }
    std::vector<std::uint8_t> frame{kRequestMagic, protocol_version,
                                    kInformationType};
    append_crc(frame);
    return frame;
}

std::vector<std::uint8_t> make_telemetry_request(
    std::uint8_t protocol_version)
{
    if (!is_supported_version(protocol_version)) {
        throw std::invalid_argument("unsupported FPGA protocol version");
    }
    std::vector<std::uint8_t> frame{kRequestMagic, protocol_version,
                                    kTelemetryType};
    append_crc(frame);
    return frame;
}

std::vector<std::uint8_t> make_search_request(
    const std::vector<std::uint64_t>& groups, std::size_t tile_count,
    std::uint32_t sequence, std::uint8_t protocol_version,
    const cmd05::Output& target)
{
    if (!is_supported_version(protocol_version)) {
        throw std::invalid_argument("unsupported FPGA protocol version");
    }
    if (tile_count == 0U || tile_count > kMaximumTileCount) {
        throw std::invalid_argument("FPGA tile count must be between one and eight");
    }
    if (groups.empty() || groups.size() > tile_count) {
        throw std::invalid_argument(
            "FPGA request group count exceeds the reported tile count");
    }

    const std::size_t request_size =
        kSearchRequestPrefixSize + tile_count * kDescriptorSize + kCrcSize;
    std::vector<std::uint8_t> frame{kRequestMagic, protocol_version,
                                    kSearchType};
    frame.reserve(request_size);
    append_u32(frame, sequence);
    frame.insert(frame.end(), target.begin(), target.end());
    frame.push_back(static_cast<std::uint8_t>((1U << groups.size()) - 1U));

    for (std::size_t tile = 0U; tile < tile_count; ++tile) {
        if (tile >= groups.size()) {
            frame.insert(frame.end(), kDescriptorSize, 0U);
            continue;
        }
        const cmd05::FibreCoordinates coordinates =
            cmd05::decode_fibre_group(groups[tile]);
        append_u16(frame, coordinates.outer_sum);
        append_u16(frame, coordinates.middle_sum);
        append_u16(frame, coordinates.inner_sum);
        frame.push_back(coordinates.centre_byte);
        for (unsigned byte = 0U; byte < 5U; ++byte) {
            frame.push_back(static_cast<std::uint8_t>(groups[tile] >>
                                                      (byte * 8U)));
        }
    }
    append_crc(frame);
    if (frame.size() != request_size) {
        throw std::logic_error("FPGA search request encoder produced wrong length");
    }
    return frame;
}

DeviceInformation parse_information_response(
    const std::vector<std::uint8_t>& frame)
{
    validate_response(frame, kInformationResponseSize, kInformationType);
    return DeviceInformation{
        frame[2], read_u32(frame, 4U), frame[8], read_u16(frame, 9U),
        read_u32(frame, 11U), read_u32(frame, 15U), read_u32(frame, 19U)};
}

SearchResponse parse_search_response(const std::vector<std::uint8_t>& frame,
                                     std::size_t tile_count)
{
    if (frame.size() < 4U) {
        throw std::invalid_argument("FPGA response has an invalid length");
    }
    validate_response(
        frame, response_size(frame[2], kSearchType, tile_count), kSearchType);
    if (frame[2] == kProtocolVersion2) {
        return SearchResponse{read_u32(frame, 4U), frame[8], frame[9], 0U, {},
                              read_u64(frame, 10U), read_u16(frame, 18U)};
    }

    std::vector<std::uint32_t> batch_bases;
    batch_bases.reserve(tile_count);
    for (std::size_t tile = 0U; tile < tile_count; ++tile) {
        batch_bases.push_back(read_u24(frame, 11U + tile * 3U));
    }
    const std::size_t cycles_offset = 11U + tile_count * 3U;
    return SearchResponse{
        read_u32(frame, 4U), frame[8], frame[9], frame[10],
        std::move(batch_bases), read_u64(frame, cycles_offset),
        read_u16(frame, cycles_offset + 8U)};
}

TelemetrySnapshot parse_telemetry_response(
    const std::vector<std::uint8_t>& frame)
{
    validate_response(frame, kTelemetryResponseSize, kTelemetryType);
    if (frame[5] != 0U) {
        throw std::invalid_argument(
            "FPGA telemetry response has a non-zero reserved byte");
    }
    return TelemetrySnapshot{
        frame[4], read_u16(frame, 6U), read_u16(frame, 8U),
        read_u16(frame, 10U), read_u32(frame, 12U)};
}

std::vector<VerificationInterval> verification_intervals(
    const std::vector<std::uint64_t>& groups,
    const DeviceInformation& information,
    const SearchResponse& response)
{
    if (information.tile_count == 0U ||
        information.tile_count > kMaximumTileCount ||
        information.lane_count == 0U ||
        information.lane_count % information.tile_count != 0U ||
        groups.empty() || groups.size() > information.tile_count) {
        throw std::invalid_argument("invalid FPGA search-result geometry");
    }
    const std::uint8_t geometry_mask = static_cast<std::uint8_t>(
        (1U << information.tile_count) - 1U);
    const std::uint8_t expected_active_mask = static_cast<std::uint8_t>(
        (1U << groups.size()) - 1U);
    if (response.active_mask != expected_active_mask ||
        (response.active_mask & ~geometry_mask) != 0U) {
        throw std::invalid_argument(
            "FPGA response active mask does not match supplied fibres");
    }
    if ((response.match_bitmap & ~response.active_mask) != 0U) {
        throw std::invalid_argument(
            "FPGA response reports a match on an inactive tile");
    }
    if ((response.overflow_bitmap & ~response.match_bitmap) != 0U) {
        throw std::invalid_argument(
            "FPGA response overflow mask is not a subset of matches");
    }

    if (information.protocol_version == kProtocolVersion2) {
        if (response.overflow_bitmap != 0U ||
            !response.match_batch_bases.empty()) {
            throw std::invalid_argument(
                "protocol-v2 response contains matching-batch metadata");
        }
        std::vector<VerificationInterval> intervals;
        for (std::size_t tile = 0U; tile < groups.size(); ++tile) {
            if ((response.match_bitmap & (1U << tile)) != 0U) {
                intervals.push_back(VerificationInterval{
                    tile, groups[tile], 0U, cmd05::fibre_size(groups[tile]),
                    true});
            }
        }
        return intervals;
    }

    if (information.protocol_version != kProtocolVersion3 ||
        response.match_batch_bases.size() != information.tile_count) {
        throw std::invalid_argument(
            "protocol-v3 response does not match image geometry");
    }
    const std::uint32_t lanes_per_tile =
        information.lane_count / information.tile_count;
    std::vector<VerificationInterval> intervals;
    for (std::size_t tile = 0U; tile < information.tile_count; ++tile) {
        const std::uint8_t tile_bit = static_cast<std::uint8_t>(1U << tile);
        const bool active = (response.active_mask & tile_bit) != 0U;
        const bool matched = (response.match_bitmap & tile_bit) != 0U;
        const bool overflow = (response.overflow_bitmap & tile_bit) != 0U;
        const std::uint32_t batch_base = response.match_batch_bases[tile];
        if (!active && (matched || overflow || batch_base != 0U)) {
            throw std::invalid_argument(
                "FPGA response contains data for inactive tile " +
                std::to_string(tile));
        }
        if (active && !matched) {
            if (overflow || batch_base != 0U) {
                throw std::invalid_argument(
                    "FPGA non-matching tile " + std::to_string(tile) +
                    " contains matching-batch data");
            }
            continue;
        }
        if (!matched) {
            continue;
        }

        const std::uint64_t group = groups.at(tile);
        const std::uint32_t fibre_size = cmd05::fibre_size(group);
        if (batch_base % lanes_per_tile != 0U) {
            throw std::invalid_argument(
                "FPGA matching-batch base for tile " +
                std::to_string(tile) + " is not lane-aligned");
        }
        if (batch_base >= fibre_size) {
            throw std::invalid_argument(
                "FPGA matching-batch base for tile " +
                std::to_string(tile) + " is outside the canonical fibre");
        }
        const std::uint32_t candidate_count = overflow
            ? fibre_size
            : std::min(lanes_per_tile, fibre_size - batch_base);
        intervals.push_back(VerificationInterval{
            tile, group, overflow ? 0U : batch_base, candidate_count,
            overflow});
    }
    return intervals;
}

double telemetry_temperature_celsius(std::uint16_t raw_value) noexcept
{
    const unsigned adc_code = static_cast<unsigned>(raw_value) >> 6U;
    return static_cast<double>(adc_code) * 503.975 / 1024.0 - 273.15;
}

double telemetry_supply_volts(std::uint16_t raw_value) noexcept
{
    const unsigned adc_code = static_cast<unsigned>(raw_value) >> 6U;
    return static_cast<double>(adc_code) * 3.0 / 1024.0;
}

}  // namespace keysearcher::fpga_protocol
