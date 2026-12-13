/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Encoder and decoder for the fixed-length FPGA protocol-v2 frames. Parsing
 * rejects malformed framing and CRCs before any field reaches backend policy.
 */
#include "fpga_protocol.hpp"

#include <stdexcept>

namespace keysearcher::fpga_protocol {
namespace {

constexpr std::uint8_t kRequestMagic = 0xA5U;
constexpr std::uint8_t kResponseMagic = 0x5AU;
constexpr std::uint8_t kInformationType = 0U;
constexpr std::uint8_t kSearchType = 1U;
constexpr std::size_t kSearchRequestSize = 66U;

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
        frame[2] != kProtocolVersion || frame[3] != expected_type) {
        throw std::invalid_argument("FPGA response has an invalid header");
    }
    const std::uint16_t expected_crc = read_u16(frame, frame.size() - 2U);
    const std::uint16_t actual_crc = crc16(frame.data(), frame.size() - 2U);
    if (actual_crc != expected_crc) {
        throw std::invalid_argument("FPGA response CRC does not match");
    }
}

}  // namespace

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

std::vector<std::uint8_t> make_information_request()
{
    std::vector<std::uint8_t> frame{kRequestMagic, kProtocolVersion,
                                    kInformationType};
    append_crc(frame);
    return frame;
}

std::vector<std::uint8_t> make_search_request(
    const std::array<std::uint64_t, kTileCount>& groups,
    std::size_t group_count, std::uint32_t sequence,
    const cmd05::Output& target)
{
    if (group_count == 0U || group_count > kTileCount) {
        throw std::invalid_argument("FPGA request requires one to four groups");
    }

    std::vector<std::uint8_t> frame{kRequestMagic, kProtocolVersion, kSearchType};
    frame.reserve(kSearchRequestSize);
    append_u32(frame, sequence);
    frame.insert(frame.end(), target.begin(), target.end());
    frame.push_back(static_cast<std::uint8_t>((1U << group_count) - 1U));

    for (std::size_t tile = 0U; tile < kTileCount; ++tile) {
        if (tile >= group_count) {
            frame.insert(frame.end(), 12U, 0U);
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
    if (frame.size() != kSearchRequestSize) {
        throw std::logic_error("FPGA search request encoder produced wrong length");
    }
    return frame;
}

DeviceInformation parse_information_response(
    const std::vector<std::uint8_t>& frame)
{
    validate_response(frame, kInformationResponseSize, kInformationType);
    return DeviceInformation{
        read_u32(frame, 4U), frame[8], read_u16(frame, 9U),
        read_u32(frame, 11U), read_u32(frame, 15U), read_u32(frame, 19U)};
}

SearchResponse parse_search_response(const std::vector<std::uint8_t>& frame)
{
    validate_response(frame, kSearchResponseSize, kSearchType);
    return SearchResponse{read_u32(frame, 4U), frame[8], frame[9],
                          read_u64(frame, 10U), read_u16(frame, 18U)};
}

}  // namespace keysearcher::fpga_protocol
