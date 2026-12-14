/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Protocol-v2 and protocol-v3 framing tests use bytes independently fixed by
 * the FPGA RTL simulations. They protect versioned response sizing, field
 * order, target representation, descriptor encoding and CRC byte order without
 * requiring attached hardware.
 */
#include "fpga_protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void append_crc(std::vector<std::uint8_t>& frame)
{
    const std::uint16_t crc =
        keysearcher::fpga_protocol::crc16(frame.data(), frame.size());
    frame.push_back(static_cast<std::uint8_t>(crc));
    frame.push_back(static_cast<std::uint8_t>(crc >> 8U));
}

bool rejects_information(const std::vector<std::uint8_t>& frame)
{
    try {
        (void)keysearcher::fpga_protocol::parse_information_response(frame);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

bool rejects_telemetry(const std::vector<std::uint8_t>& frame)
{
    try {
        (void)keysearcher::fpga_protocol::parse_telemetry_response(frame);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

bool rejects_search_request(const std::vector<std::uint64_t>& groups,
                            std::size_t tile_count,
                            const keysearcher::cmd05::Output& target)
{
    try {
        (void)keysearcher::fpga_protocol::make_search_request(
            groups, tile_count, 1U,
            keysearcher::fpga_protocol::kProtocolVersion2, target);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

bool rejects_verification_intervals(
    const std::vector<std::uint64_t>& groups,
    const keysearcher::fpga_protocol::DeviceInformation& information,
    const keysearcher::fpga_protocol::SearchResponse& response)
{
    try {
        (void)keysearcher::fpga_protocol::verification_intervals(
            groups, information, response);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

int main()
{
    using namespace keysearcher::fpga_protocol;

    const std::vector<std::uint8_t> information_request =
        make_information_request(kProtocolVersion2);
    const std::vector<std::uint8_t> expected_request{0xA5U, 0x02U, 0x00U,
                                                     0x92U, 0xFCU};
    if (information_request != expected_request) {
        std::cerr << "information request differs from RTL fixture\n";
        return EXIT_FAILURE;
    }
    const std::vector<std::uint8_t> version3_information_request =
        make_information_request(kProtocolVersion3);
    const std::vector<std::uint8_t> expected_version3_information_request{
        0xA5U, 0x03U, 0x00U, 0xA3U, 0xCFU};
    if (version3_information_request != expected_version3_information_request) {
        std::cerr << "protocol-v3 information request differs from RTL fixture\n";
        return EXIT_FAILURE;
    }

    const std::vector<std::uint8_t> telemetry_request =
        make_telemetry_request(kProtocolVersion2);
    const std::vector<std::uint8_t> expected_telemetry_request{
        0xA5U, 0x02U, 0x02U, 0xD0U, 0xDCU};
    if (telemetry_request != expected_telemetry_request) {
        std::cerr << "telemetry request differs from RTL fixture\n";
        return EXIT_FAILURE;
    }
    const std::vector<std::uint8_t> version3_telemetry_request =
        make_telemetry_request(kProtocolVersion3);
    const std::vector<std::uint8_t> expected_version3_telemetry_request{
        0xA5U, 0x03U, 0x02U, 0xE1U, 0xEFU};
    if (version3_telemetry_request != expected_version3_telemetry_request) {
        std::cerr << "protocol-v3 telemetry request differs from RTL fixture\n";
        return EXIT_FAILURE;
    }

    const std::vector<std::uint8_t> information_frame{
        0xA5U, 0x5AU, 0x02U, 0x00U, 0x01U, 0x00U, 0x02U, 0x00U, 0x04U,
        0x00U, 0x01U, 0x00U, 0xE1U, 0xF5U, 0x05U, 0x00U, 0xC2U, 0xEBU,
        0x0BU, 0x1FU, 0x00U, 0x00U, 0x00U, 0x7AU, 0xEFU,
    };
    const DeviceInformation information =
        parse_information_response(information_frame);
    if (information.protocol_version != kProtocolVersion2 ||
        information.build_id != 0x00020001U || information.tile_count != 4U ||
        information.lane_count != 256U ||
        information.slow_clock_hz != 100000000U ||
        information.fast_clock_hz != 200000000U ||
        information.features != 0x1FU) {
        std::cerr << "information response fields were decoded incorrectly\n";
        return EXIT_FAILURE;
    }

    std::vector<std::uint8_t> damaged_information = information_frame;
    damaged_information[12] ^= 1U;
    if (!rejects_information(damaged_information)) {
        std::cerr << "information parser accepted a damaged CRC payload\n";
        return EXIT_FAILURE;
    }

    const keysearcher::cmd05::Output target{
        0xA0U, 0x86U, 0x0CU, 0x28U, 0x4EU, 0x94U, 0xB9U, 0xB6U};
    const std::vector<std::uint64_t> groups{0x12F684C26ULL, 1U};
    const std::vector<std::uint8_t> search_request =
        make_search_request(
            groups, 4U, 0x12345678U, kProtocolVersion2, target);
    if (search_request.size() != 66U || search_request[3] != 0x78U ||
        search_request[6] != 0x12U || search_request[15] != 0x03U ||
        !std::equal(target.begin(), target.end(), search_request.begin() + 7) ||
        search_request[16] != 0x4CU || search_request[18] != 0x4CU ||
        search_request[20] != 0x4CU || search_request[22] != 0x26U ||
        search_request[23] != 0x26U || search_request[24] != 0x4CU ||
        search_request[25] != 0x68U || search_request[26] != 0x2FU ||
        search_request[27] != 0x01U) {
        std::cerr << "search request differs from canonical fibre fixture\n";
        return EXIT_FAILURE;
    }

    // Protocol v2 uses the information response to select the request length.
    // This fixture is independently shared with the seven-tile host utility.
    const std::vector<std::uint64_t> seven_groups{0U, 1U, 2U, 3U,
                                                  4U, 5U, 6U};
    const std::vector<std::uint8_t> seven_tile_request =
        make_search_request(
            seven_groups, 7U, 3U, kProtocolVersion2, target);
    const std::vector<std::uint8_t> expected_last_descriptor{
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x06U, 0x06U, 0x00U, 0x00U, 0x00U, 0x00U};
    if (seven_tile_request.size() != 102U ||
        seven_tile_request[15] != 0x7FU ||
        !std::equal(expected_last_descriptor.begin(),
                    expected_last_descriptor.end(),
                    seven_tile_request.begin() + 88) ||
        seven_tile_request[100] != 0x70U ||
        seven_tile_request[101] != 0x17U) {
        std::cerr << "seven-tile request differs from protocol-v2 fixture\n";
        return EXIT_FAILURE;
    }

    // The current maximum-throughput image reports five physical tiles. A
    // full request therefore contains five descriptors and uses mask 0x1f.
    const std::vector<std::uint64_t> five_groups{0U, 1U, 2U, 3U, 4U};
    const std::vector<std::uint8_t> five_tile_request =
        make_search_request(
            five_groups, 5U, 4U, kProtocolVersion2, target);
    const std::vector<std::uint8_t> expected_fifth_descriptor{
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x04U, 0x04U, 0x00U, 0x00U, 0x00U, 0x00U};
    const std::uint16_t five_tile_crc = crc16(five_tile_request.data(), 76U);
    if (five_tile_request.size() != 78U ||
        five_tile_request[15] != 0x1FU ||
        !std::equal(expected_fifth_descriptor.begin(),
                    expected_fifth_descriptor.end(),
                    five_tile_request.begin() + 64) ||
        five_tile_request[76] != static_cast<std::uint8_t>(five_tile_crc) ||
        five_tile_request[77] !=
            static_cast<std::uint8_t>(five_tile_crc >> 8U)) {
        std::cerr << "five-tile request differs from protocol-v2 fixture\n";
        return EXIT_FAILURE;
    }
    if (!rejects_search_request({}, 7U, target) ||
        !rejects_search_request({0U}, 0U, target) ||
        !rejects_search_request({0U}, 9U, target) ||
        !rejects_search_request({0U, 1U}, 1U, target)) {
        std::cerr << "search request encoder accepted invalid geometry\n";
        return EXIT_FAILURE;
    }
    const std::uint16_t request_crc = crc16(search_request.data(), 64U);
    if (search_request[64] != static_cast<std::uint8_t>(request_crc) ||
        search_request[65] != static_cast<std::uint8_t>(request_crc >> 8U)) {
        std::cerr << "search request CRC byte order is incorrect\n";
        return EXIT_FAILURE;
    }

    std::vector<std::uint8_t> search_frame{
        0xA5U, 0x5AU, 0x02U, 0x01U, 0x78U, 0x56U, 0x34U, 0x12U,
        0x03U, 0x01U, 0x15U, 0xCDU, 0x5BU, 0x07U, 0x00U, 0x00U,
        0x00U, 0x00U, 0x00U, 0x00U,
    };
    append_crc(search_frame);
    const SearchResponse response = parse_search_response(search_frame, 4U);
    if (response.sequence != 0x12345678U || response.active_mask != 0x03U ||
        response.match_bitmap != 0x01U || response.overflow_bitmap != 0U ||
        !response.match_batch_bases.empty() ||
        response.execution_cycles != 123456789ULL || response.status != 0U) {
        std::cerr << "search response fields were decoded incorrectly\n";
        return EXIT_FAILURE;
    }

    std::vector<std::uint8_t> version3_search_frame{
        0xA5U, 0x5AU, 0x03U, 0x01U, 0x78U, 0x56U, 0x34U, 0x12U,
        0x05U, 0x05U, 0x04U,
        0x00U, 0x00U, 0x00U,
        0x00U, 0x00U, 0x00U,
        0xC0U, 0xFFU, 0xFFU,
        0x00U, 0x00U, 0x00U,
        0x15U, 0xCDU, 0x5BU, 0x07U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x00U, 0x00U,
    };
    append_crc(version3_search_frame);
    const SearchResponse version3_response =
        parse_search_response(version3_search_frame, 4U);
    const std::vector<std::uint32_t> expected_batch_bases{
        0U, 0U, 0xFFFFC0U, 0U};
    if (version3_response.sequence != 0x12345678U ||
        version3_response.active_mask != 0x05U ||
        version3_response.match_bitmap != 0x05U ||
        version3_response.overflow_bitmap != 0x04U ||
        version3_response.match_batch_bases != expected_batch_bases ||
        version3_response.execution_cycles != 123456789ULL ||
        version3_response.status != 0U ||
        response_size(kProtocolVersion3, 1U, 4U) != 35U) {
        std::cerr << "protocol-v3 search response fields were decoded incorrectly\n";
        return EXIT_FAILURE;
    }

    const DeviceInformation version3_information{
        kProtocolVersion3, 0x0002000BU, 5U, 400U, 100000000U, 150000000U,
        0x7FU};
    const keysearcher::cmd05::Key large_key{
        0x7FU, 0x7FU, 0x7FU, 0x7FU, 0x7FU, 0x7FU, 0x7FU};
    const keysearcher::cmd05::Key short_key{
        0x02U, 0x02U, 0x02U, 0x00U, 0x02U, 0x02U, 0x02U};
    const std::uint64_t large_group =
        keysearcher::cmd05::encode_fibre_group(large_key);
    const std::uint64_t short_group =
        keysearcher::cmd05::encode_fibre_group(short_key);
    const std::vector<std::uint64_t> recovery_groups{large_group, short_group};
    const SearchResponse bounded_matches{
        1U, 0x03U, 0x03U, 0U, {160U, 80U, 0U, 0U, 0U}, 100U, 0U};
    const std::vector<VerificationInterval> bounded_intervals =
        verification_intervals(
            recovery_groups, version3_information, bounded_matches);
    if (bounded_intervals.size() != 2U ||
        bounded_intervals[0].tile != 0U ||
        bounded_intervals[0].first_ordinal != 160U ||
        bounded_intervals[0].candidate_count != 80U ||
        bounded_intervals[0].exhaustive ||
        bounded_intervals[1].tile != 1U ||
        bounded_intervals[1].first_ordinal != 80U ||
        bounded_intervals[1].candidate_count != 45U ||
        bounded_intervals[1].exhaustive) {
        std::cerr << "protocol-v3 match batches selected wrong CPU intervals\n";
        return EXIT_FAILURE;
    }

    SearchResponse overflow_match = bounded_matches;
    overflow_match.active_mask = 0x01U;
    overflow_match.match_bitmap = 0x01U;
    overflow_match.overflow_bitmap = 0x01U;
    overflow_match.match_batch_bases = {160U, 0U, 0U, 0U, 0U};
    const std::vector<VerificationInterval> overflow_intervals =
        verification_intervals(
            {large_group}, version3_information, overflow_match);
    if (overflow_intervals.size() != 1U ||
        overflow_intervals[0].first_ordinal != 0U ||
        overflow_intervals[0].candidate_count !=
            keysearcher::cmd05::fibre_size(large_group) ||
        !overflow_intervals[0].exhaustive) {
        std::cerr << "protocol-v3 overflow did not select the complete fibre\n";
        return EXIT_FAILURE;
    }

    SearchResponse malformed = overflow_match;
    malformed.match_bitmap = 0U;
    if (!rejects_verification_intervals(
            {large_group}, version3_information, malformed)) {
        std::cerr << "verification policy accepted overflow without a match\n";
        return EXIT_FAILURE;
    }
    malformed = bounded_matches;
    malformed.active_mask = 0x01U;
    if (!rejects_verification_intervals(
            {large_group}, version3_information, malformed)) {
        std::cerr << "verification policy accepted inactive-tile data\n";
        return EXIT_FAILURE;
    }
    malformed = overflow_match;
    malformed.match_batch_bases[0] = 1U;
    if (!rejects_verification_intervals(
            {large_group}, version3_information, malformed)) {
        std::cerr << "verification policy accepted an unaligned batch base\n";
        return EXIT_FAILURE;
    }
    malformed = overflow_match;
    malformed.match_batch_bases[0] =
        keysearcher::cmd05::fibre_size(large_group);
    if (!rejects_verification_intervals(
            {large_group}, version3_information, malformed)) {
        std::cerr << "verification policy accepted a batch outside its fibre\n";
        return EXIT_FAILURE;
    }

    const DeviceInformation version2_information{
        kProtocolVersion2, 0x00020008U, 5U, 360U, 100000000U, 150000000U,
        0x3FU};
    const SearchResponse version2_match{
        1U, 0x01U, 0x01U, 0U, {}, 100U, 0U};
    const std::vector<VerificationInterval> version2_intervals =
        verification_intervals(
            {large_group}, version2_information, version2_match);
    if (version2_intervals.size() != 1U ||
        !version2_intervals[0].exhaustive ||
        version2_intervals[0].candidate_count !=
            keysearcher::cmd05::fibre_size(large_group)) {
        std::cerr << "protocol-v2 match no longer selects a complete fibre\n";
        return EXIT_FAILURE;
    }

    std::vector<std::uint8_t> telemetry_frame{
        0xA5U, 0x5AU, 0x02U, 0x02U, 0x01U, 0x00U, 0x34U, 0x12U,
        0x78U, 0x56U, 0xBCU, 0x9AU, 0x2AU, 0x00U, 0x00U, 0x00U,
    };
    append_crc(telemetry_frame);
    const TelemetrySnapshot telemetry =
        parse_telemetry_response(telemetry_frame);
    if (telemetry.status != 0x01U ||
        telemetry.temperature_raw != 0x1234U ||
        telemetry.vccint_raw != 0x5678U ||
        telemetry.vccaux_raw != 0x9ABCU || telemetry.sample_counter != 42U) {
        std::cerr << "telemetry response fields were decoded incorrectly\n";
        return EXIT_FAILURE;
    }
    if (std::abs(telemetry_temperature_celsius(0x8000U) - (-21.1625)) >
            0.0001 ||
        std::abs(telemetry_supply_volts(0x8000U) - 1.5) > 0.000001) {
        std::cerr << "System Monitor telemetry conversion is incorrect\n";
        return EXIT_FAILURE;
    }
    std::vector<std::uint8_t> reserved_telemetry = telemetry_frame;
    reserved_telemetry.resize(reserved_telemetry.size() - 2U);
    reserved_telemetry[5] = 0x01U;
    append_crc(reserved_telemetry);
    if (!rejects_telemetry(reserved_telemetry)) {
        std::cerr << "telemetry parser accepted a non-zero reserved byte\n";
        return EXIT_FAILURE;
    }

    std::cout << "keysearcher FPGA protocol tests passed\n";
    return EXIT_SUCCESS;
}
