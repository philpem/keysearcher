/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * End-to-end FPGA backend test using a pseudoterminal as the UART. A minimal
 * six-tile protocol-v3 peer advertises the latest production geometry, then
 * reports the matching batch containing the all-zero key. The backend must
 * limit each request to five active tiles, decode the advisory System Monitor
 * snapshot, hold
 * exclusive UART ownership, retry a damaged response without changing its
 * sequence, recheck capabilities between batches, recover and independently
 * verify the exact key, account for every active fibre and publish progress.
 * A separate zero-match response provides an explicit negative smoke vector;
 * this validates the host protocol path, while physical FPGA qualification is
 * still required to establish bitstream algorithm correctness.
 */
#include <keysearcher/cmd05.hpp>
#include <keysearcher/fpga_backend.hpp>

#include "fpga_protocol.hpp"

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::chrono::seconds kIoTimeout{5};
constexpr std::size_t kMockTileCount = 6U;
constexpr std::size_t kConfiguredMaximumActiveTiles = 5U;
constexpr std::uint64_t kSearchGroupCount = 6U;
constexpr std::size_t kMockSearchRequestSize = 18U + kMockTileCount * 12U;

class FileDescriptor {
public:
    explicit FileDescriptor(int descriptor) : descriptor_(descriptor) {}
    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    ~FileDescriptor()
    {
        if (descriptor_ >= 0) {
            close(descriptor_);
        }
    }
    int get() const noexcept { return descriptor_; }

private:
    int descriptor_;
};

void wait_for(int descriptor, short events)
{
    pollfd watched{descriptor, events, 0};
    const int result = poll(&watched, 1U,
                            static_cast<int>(kIoTimeout.count() * 1000));
    if (result <= 0 || (watched.revents & events) == 0) {
        throw std::runtime_error("mock FPGA UART timed out");
    }
    if ((watched.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        throw std::runtime_error("mock FPGA UART disconnected");
    }
}

std::vector<std::uint8_t> read_exact(int descriptor, std::size_t size)
{
    std::vector<std::uint8_t> bytes(size);
    std::size_t offset = 0U;
    while (offset < size) {
        wait_for(descriptor, POLLIN);
        const ssize_t received =
            read(descriptor, bytes.data() + offset, size - offset);
        if (received > 0) {
            offset += static_cast<std::size_t>(received);
        } else if (received == 0) {
            throw std::runtime_error("mock FPGA UART reached end of input");
        } else if (errno != EINTR) {
            throw std::runtime_error(std::string("mock FPGA UART read failed: ") +
                                     std::strerror(errno));
        }
    }
    return bytes;
}

void write_all(int descriptor, const std::vector<std::uint8_t>& bytes)
{
    std::size_t offset = 0U;
    while (offset < bytes.size()) {
        wait_for(descriptor, POLLOUT);
        const ssize_t written =
            write(descriptor, bytes.data() + offset, bytes.size() - offset);
        if (written > 0) {
            offset += static_cast<std::size_t>(written);
        } else if (written < 0 && errno != EINTR) {
            throw std::runtime_error(std::string("mock FPGA UART write failed: ") +
                                     std::strerror(errno));
        }
    }
}

void append_crc(std::vector<std::uint8_t>& frame)
{
    const std::uint16_t crc =
        keysearcher::fpga_protocol::crc16(frame.data(), frame.size());
    frame.push_back(static_cast<std::uint8_t>(crc));
    frame.push_back(static_cast<std::uint8_t>(crc >> 8U));
}

void answer_information_request(int descriptor, bool discovery = false)
{
    const std::vector<std::uint8_t> request =
        read_exact(descriptor, discovery ? 10U : 5U);
    std::vector<std::uint8_t> expected =
        keysearcher::fpga_protocol::make_information_request(
            keysearcher::fpga_protocol::kProtocolVersion3);
    if (discovery) {
        const std::vector<std::uint8_t> version2 =
            keysearcher::fpga_protocol::make_information_request(
                keysearcher::fpga_protocol::kProtocolVersion2);
        expected.insert(expected.end(), version2.begin(), version2.end());
    }
    if (request != expected) {
        throw std::runtime_error("backend sent an invalid information request");
    }
    std::vector<std::uint8_t> response{
        0xA5U, 0x5AU, 0x03U, 0x00U, 0x19U, 0x00U, 0x02U, 0x00U, 0x06U,
        0x40U, 0x05U, 0x00U, 0xE1U, 0xF5U, 0x05U, 0x80U, 0xB2U, 0xE6U,
        0x0EU, 0x7FU, 0x00U, 0x00U, 0x00U,
    };
    append_crc(response);
    write_all(descriptor, response);
}

void answer_telemetry_request(int descriptor)
{
    const std::vector<std::uint8_t> request = read_exact(descriptor, 5U);
    if (request != keysearcher::fpga_protocol::make_telemetry_request(
                       keysearcher::fpga_protocol::kProtocolVersion3)) {
        throw std::runtime_error("backend sent an invalid telemetry request");
    }
    std::vector<std::uint8_t> response{
        0xA5U, 0x5AU, 0x03U, 0x02U, 0x01U, 0x00U, 0x40U, 0xA1U,
        0x50U, 0x55U, 0x90U, 0x99U, 0x07U, 0x00U, 0x00U, 0x00U,
    };
    append_crc(response);
    write_all(descriptor, response);
}

std::vector<std::uint8_t> search_response(
    const std::vector<std::uint8_t>& request, std::uint8_t match_bitmap,
    std::uint8_t overflow_bitmap = 0U)
{
    std::vector<std::uint8_t> response{
        0xA5U, 0x5AU, 0x03U, 0x01U,
        request[3], request[4], request[5], request[6],
        request[15], match_bitmap, overflow_bitmap,
        // Six little-endian uint24 batch bases. The mock match is in batch 0.
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x01U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x00U, 0x00U,
    };
    append_crc(response);
    return response;
}

void expect_search_request(int descriptor,
                           const std::vector<std::uint64_t>& groups,
                           std::uint32_t sequence,
                           const keysearcher::cmd05::Output& target,
                           std::uint8_t match_bitmap,
                           bool damage_response,
                           std::uint8_t overflow_bitmap = 0U)
{
    const std::vector<std::uint8_t> request =
        read_exact(descriptor, kMockSearchRequestSize);
    const std::vector<std::uint8_t> expected =
        keysearcher::fpga_protocol::make_search_request(
            groups, kMockTileCount, sequence,
            keysearcher::fpga_protocol::kProtocolVersion3, target);
    if (request != expected) {
        throw std::runtime_error("backend sent an invalid search request");
    }
    std::vector<std::uint8_t> response =
        search_response(request, match_bitmap, overflow_bitmap);
    if (damage_response) {
        response.back() ^= 1U;
    }
    write_all(descriptor, response);
}

bool version2_discovery_works()
{
    const int master_descriptor = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
    if (master_descriptor < 0 || grantpt(master_descriptor) != 0 ||
        unlockpt(master_descriptor) != 0) {
        return false;
    }
    FileDescriptor master(master_descriptor);
    const char* slave_name = ptsname(master.get());
    if (slave_name == nullptr) {
        return false;
    }
    FileDescriptor retained_slave(
        open(slave_name, O_RDWR | O_NOCTTY | O_CLOEXEC));
    if (retained_slave.get() < 0) {
        return false;
    }

    std::exception_ptr emulator_failure;
    std::thread emulator([&]() {
        try {
            std::vector<std::uint8_t> expected =
                keysearcher::fpga_protocol::make_information_request(
                    keysearcher::fpga_protocol::kProtocolVersion3);
            const std::vector<std::uint8_t> version2 =
                keysearcher::fpga_protocol::make_information_request(
                    keysearcher::fpga_protocol::kProtocolVersion2);
            expected.insert(expected.end(), version2.begin(), version2.end());
            if (read_exact(master.get(), expected.size()) != expected) {
                throw std::runtime_error(
                    "backend sent an invalid dual-version discovery probe");
            }
            std::vector<std::uint8_t> response{
                0xA5U, 0x5AU, 0x02U, 0x00U, 0x08U, 0x00U, 0x02U, 0x00U,
                0x05U, 0x68U, 0x01U, 0x00U, 0xE1U, 0xF5U, 0x05U, 0x80U,
                0xD1U, 0xF0U, 0x08U, 0x3FU, 0x00U, 0x00U, 0x00U,
            };
            append_crc(response);
            write_all(master.get(), response);
        } catch (...) {
            emulator_failure = std::current_exception();
        }
    });

    bool passed = false;
    try {
        const std::unique_ptr<keysearcher::FpgaBackend> backend =
            keysearcher::make_fpga_uart_backend("test-v2", slave_name);
        passed = backend->backend_version() ==
                     "fpga-uart-v2.build-00020008" &&
                 backend->configuration_fingerprint() ==
                     "fpga-uart-v2.build-00020008.tiles-5.active-tiles-5."
                     "lanes-360.clocks-"
                     "100000000-150000000.features-0000003f";
    } catch (const std::exception&) {
        passed = false;
    }
    emulator.join();
    return passed && !emulator_failure;
}

}  // namespace

int main()
{
    const std::string all_feature_names =
        "runtime target, CRC-16 protection, active-tile mask, tile match "
        "bitmap, sequence numbers, telemetry, matching-batch reporting";
    if (keysearcher::describe_fpga_features(keysearcher::kFpgaKnownFeatures) !=
            all_feature_names ||
        keysearcher::describe_fpga_features(0x80000000U) !=
            "unknown bits 0x80000000" ||
        keysearcher::describe_fpga_features(
            keysearcher::kFpgaFeatureTelemetry | 0x80000000U) !=
            "telemetry, unknown bits 0x80000000" ||
        keysearcher::describe_fpga_features(0U) != "none") {
        std::cerr << "FPGA feature flags have incorrect human-readable names\n";
        return EXIT_FAILURE;
    }
    if (!version2_discovery_works()) {
        std::cerr << "FPGA backend did not retain protocol-v2 compatibility\n";
        return EXIT_FAILURE;
    }

    const int master_descriptor = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
    if (master_descriptor < 0 || grantpt(master_descriptor) != 0 ||
        unlockpt(master_descriptor) != 0) {
        std::cerr << "cannot create mock FPGA pseudoterminal\n";
        return EXIT_FAILURE;
    }
    FileDescriptor master(master_descriptor);
    const char* slave_name = ptsname(master.get());
    if (slave_name == nullptr) {
        std::cerr << "cannot resolve mock FPGA pseudoterminal path\n";
        return EXIT_FAILURE;
    }
    // Keep one slave descriptor open across the backend's capability-query and
    // search sessions so the master side never observes a transient hangup.
    FileDescriptor retained_slave(open(slave_name, O_RDWR | O_NOCTTY | O_CLOEXEC));
    if (retained_slave.get() < 0) {
        std::cerr << "cannot open mock FPGA pseudoterminal slave\n";
        return EXIT_FAILURE;
    }

    const keysearcher::cmd05::Key expected_key{};
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(expected_key);
    std::exception_ptr emulator_failure;
    std::thread emulator([&]() {
        try {
            answer_information_request(master.get(), true);
            answer_telemetry_request(master.get());
            answer_information_request(master.get());
            const std::vector<std::uint64_t> first_batch{0U, 1U, 2U, 3U, 4U};
            expect_search_request(
                master.get(), first_batch, 1U, target, 0x01U, true);
            expect_search_request(
                master.get(), first_batch, 1U, target, 0x01U, false);
            answer_information_request(master.get());
            expect_search_request(
                master.get(), {5U}, 2U, target, 0x00U, false);
            answer_information_request(master.get());
            expect_search_request(
                master.get(), {0U}, 3U, target, 0x01U, false, 0x01U);
            answer_information_request(master.get());
            expect_search_request(
                master.get(), {1U}, 4U, target, 0x00U, false);
        } catch (...) {
            emulator_failure = std::current_exception();
            try {
                std::rethrow_exception(emulator_failure);
            } catch (const std::exception& error) {
                std::cerr << "mock FPGA failed while backend was active: "
                          << error.what() << '\n';
            }
        }
    });

    bool candidate_reported = false;
    std::uint64_t completed_groups = 0U;
    int status = EXIT_SUCCESS;
    try {
        std::unique_ptr<keysearcher::FpgaBackend> backend =
            keysearcher::make_fpga_uart_backend(
                "test-fpga", slave_name, kConfiguredMaximumActiveTiles);
        if (backend->backend_version() != "fpga-uart-v3.build-00020019" ||
            backend->configuration_fingerprint() !=
                "fpga-uart-v3.build-00020019.tiles-6.active-tiles-5."
                "lanes-1344.clocks-100000000-250000000.features-0000007f") {
            throw std::runtime_error(
                "FPGA backend fingerprint omitted discovered image capabilities");
        }
        const keysearcher::FpgaCapabilities capabilities =
            backend->capabilities();
        if (capabilities.protocol_version != 3U ||
            capabilities.build_id != 0x00020019U ||
            capabilities.physical_tile_count != kMockTileCount ||
            capabilities.active_tile_limit != kConfiguredMaximumActiveTiles ||
            capabilities.lane_count != 1344U ||
            capabilities.slow_clock_hz != 100000000U ||
            capabilities.fast_clock_hz != 250000000U ||
            capabilities.features != 0x7FU) {
            throw std::runtime_error(
                "FPGA backend did not expose discovered capabilities");
        }
        const std::optional<keysearcher::FpgaTelemetry> telemetry =
            backend->telemetry();
        if (!telemetry || telemetry->status != 0x01U ||
            telemetry->temperature_raw != 0xA140U ||
            telemetry->vccint_raw != 0x5550U ||
            telemetry->vccaux_raw != 0x9990U ||
            telemetry->sample_counter != 7U ||
            std::abs(telemetry->temperature_celsius - 44.29519042968752) >
                0.0001 ||
            std::abs(telemetry->vccint_volts - 0.9990234375) > 0.000001 ||
            std::abs(telemetry->vccaux_volts - 1.798828125) > 0.000001) {
            throw std::runtime_error(
                "FPGA backend telemetry differs from the wire snapshot");
        }
        errno = 0;
        const int competing_descriptor =
            open(slave_name, O_RDWR | O_NOCTTY | O_CLOEXEC);
        if (competing_descriptor >= 0 || errno != EBUSY) {
            if (competing_descriptor >= 0) {
                close(competing_descriptor);
            }
            throw std::runtime_error(
                "FPGA backend did not retain exclusive UART ownership");
        }
        const keysearcher::SearchResult result = backend->search(
            0U, kSearchGroupCount, target,
            [&](const keysearcher::cmd05::Key& candidate) {
                candidate_reported = candidate == expected_key;
            },
            [&](std::uint64_t groups) { completed_groups = groups; });
        std::uint64_t expected_candidates = 0U;
        for (std::uint64_t group = 0U; group < kSearchGroupCount; ++group) {
            expected_candidates += keysearcher::cmd05::fibre_size(group);
        }
        if (result.candidates_tested != expected_candidates ||
            result.candidates_found != 1U || !candidate_reported ||
            completed_groups != kSearchGroupCount) {
            std::cerr << "FPGA backend did not recover the mock match\n";
            status = EXIT_FAILURE;
        }
        bool overflow_candidate_reported = false;
        const keysearcher::SearchResult overflow_result = backend->search(
            0U, 1U, target,
            [&](const keysearcher::cmd05::Key& candidate) {
                overflow_candidate_reported = candidate == expected_key;
            },
            {});
        if (overflow_result.candidates_tested != 1U ||
            overflow_result.candidates_found != 1U ||
            !overflow_candidate_reported) {
            std::cerr << "FPGA backend did not recover an overflow fibre\n";
            status = EXIT_FAILURE;
        }
        bool negative_candidate_reported = false;
        std::uint64_t negative_completed_groups = 0U;
        const keysearcher::SearchResult negative_result = backend->search(
            1U, 2U, target,
            [&](const keysearcher::cmd05::Key&) {
                negative_candidate_reported = true;
            },
            [&](std::uint64_t groups) {
                negative_completed_groups = groups;
            });
        if (negative_result.candidates_tested != 1U ||
            negative_result.candidates_found != 0U ||
            negative_candidate_reported || negative_completed_groups != 1U) {
            std::cerr << "FPGA backend negative smoke reported a match\n";
            status = EXIT_FAILURE;
        }
    } catch (const std::exception& error) {
        std::cerr << "FPGA backend test failed: " << error.what() << '\n';
        status = EXIT_FAILURE;
    }
    emulator.join();
    if (emulator_failure) {
        try {
            std::rethrow_exception(emulator_failure);
        } catch (const std::exception& error) {
            std::cerr << "mock FPGA failed: " << error.what() << '\n';
        }
        status = EXIT_FAILURE;
    }
    if (status == EXIT_SUCCESS) {
        std::cout << "keysearcher FPGA backend test passed\n";
    }
    return status;
}
