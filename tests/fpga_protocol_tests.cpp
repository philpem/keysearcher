/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Protocol-v2 framing tests use bytes independently fixed by the FPGA RTL
 * simulation. They protect field order, target representation, descriptor
 * encoding and CRC byte order without requiring attached hardware.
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
            groups, tile_count, 1U, target);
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
        make_information_request();
    const std::vector<std::uint8_t> expected_request{0xA5U, 0x02U, 0x00U,
                                                     0x92U, 0xFCU};
    if (information_request != expected_request) {
        std::cerr << "information request differs from RTL fixture\n";
        return EXIT_FAILURE;
    }

    const std::vector<std::uint8_t> telemetry_request =
        make_telemetry_request();
    const std::vector<std::uint8_t> expected_telemetry_request{
        0xA5U, 0x02U, 0x02U, 0xD0U, 0xDCU};
    if (telemetry_request != expected_telemetry_request) {
        std::cerr << "telemetry request differs from RTL fixture\n";
        return EXIT_FAILURE;
    }

    const std::vector<std::uint8_t> information_frame{
        0xA5U, 0x5AU, 0x02U, 0x00U, 0x01U, 0x00U, 0x02U, 0x00U, 0x04U,
        0x00U, 0x01U, 0x00U, 0xE1U, 0xF5U, 0x05U, 0x00U, 0xC2U, 0xEBU,
        0x0BU, 0x1FU, 0x00U, 0x00U, 0x00U, 0x7AU, 0xEFU,
    };
    const DeviceInformation information =
        parse_information_response(information_frame);
    if (information.build_id != 0x00020001U || information.tile_count != 4U ||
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
        make_search_request(groups, 4U, 0x12345678U, target);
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
        make_search_request(seven_groups, 7U, 3U, target);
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
        make_search_request(five_groups, 5U, 4U, target);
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
    const SearchResponse response = parse_search_response(search_frame);
    if (response.sequence != 0x12345678U || response.active_mask != 0x03U ||
        response.match_bitmap != 0x01U ||
        response.execution_cycles != 123456789ULL || response.status != 0U) {
        std::cerr << "search response fields were decoded incorrectly\n";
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
