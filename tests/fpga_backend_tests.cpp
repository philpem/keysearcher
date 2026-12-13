/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * End-to-end FPGA backend test using a pseudoterminal as the UART. A minimal
 * seven-tile protocol-v2 peer advertises its geometry and reports the fibre
 * containing the all-zero key. The backend must size the request from the
 * capability response, recover and independently verify the exact key, account
 * for every active fibre and publish progress.
 */
#include <keysearcher/cmd05.hpp>
#include <keysearcher/fpga_backend.hpp>

#include "fpga_protocol.hpp"

#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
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
constexpr std::size_t kMockTileCount = 7U;
constexpr std::size_t kMockSearchRequestSize = 18U + kMockTileCount * 12U;
constexpr std::uint8_t kMockActiveMask =
    static_cast<std::uint8_t>((1U << kMockTileCount) - 1U);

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

void answer_information_request(int descriptor)
{
    const std::vector<std::uint8_t> request = read_exact(descriptor, 5U);
    if (request != keysearcher::fpga_protocol::make_information_request()) {
        throw std::runtime_error("backend sent an invalid information request");
    }
    const std::vector<std::uint8_t> response{
        0xA5U, 0x5AU, 0x02U, 0x00U, 0x02U, 0x00U, 0x02U, 0x00U, 0x07U,
        0xC0U, 0x01U, 0x00U, 0xE1U, 0xF5U, 0x05U, 0x00U, 0xC2U, 0xEBU,
        0x0BU, 0x1FU, 0x00U, 0x00U, 0x00U, 0x9EU, 0x02U,
    };
    write_all(descriptor, response);
}

void answer_matching_search(int descriptor,
                            const keysearcher::cmd05::Output& expected_target)
{
    const std::vector<std::uint8_t> request =
        read_exact(descriptor, kMockSearchRequestSize);
    const std::uint16_t expected_crc =
        keysearcher::fpga_protocol::crc16(request.data(), request.size() - 2U);
    const std::uint16_t received_crc =
        static_cast<std::uint16_t>(request[kMockSearchRequestSize - 2U]) |
        static_cast<std::uint16_t>(
            static_cast<unsigned>(request[kMockSearchRequestSize - 1U]) << 8U);
    if (request[0] != 0xA5U || request[1] != 0x02U || request[2] != 0x01U ||
        request[15] != kMockActiveMask || received_crc != expected_crc ||
        !std::equal(expected_target.begin(), expected_target.end(),
                    request.begin() + 7U)) {
        throw std::runtime_error("backend sent an invalid search request");
    }
    for (std::size_t tile = 0U; tile < kMockTileCount; ++tile) {
        const std::size_t descriptor_offset = 16U + tile * 12U;
        if (request[descriptor_offset + 7U] != tile ||
            request[descriptor_offset + 8U] != 0U ||
            request[descriptor_offset + 9U] != 0U ||
            request[descriptor_offset + 10U] != 0U ||
            request[descriptor_offset + 11U] != 0U) {
            throw std::runtime_error(
                "backend encoded the wrong group for a seven-tile request");
        }
    }

    std::vector<std::uint8_t> response{
        0xA5U, 0x5AU, 0x02U, 0x01U,
        request[3], request[4], request[5], request[6],
        kMockActiveMask, 0x01U,
        0x01U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U, 0x00U,
        0x00U, 0x00U,
    };
    append_crc(response);
    write_all(descriptor, response);
}

}  // namespace

int main()
{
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
            answer_information_request(master.get());
            answer_information_request(master.get());
            answer_matching_search(master.get(), target);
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
        const std::unique_ptr<keysearcher::SearchBackend> backend =
            keysearcher::make_fpga_uart_backend("test-fpga", slave_name);
        const keysearcher::SearchResult result = backend->search(
            0U, kMockTileCount, target,
            [&](const keysearcher::cmd05::Key& candidate) {
                candidate_reported = candidate == expected_key;
            },
            [&](std::uint64_t groups) { completed_groups = groups; });
        std::uint64_t expected_candidates = 0U;
        for (std::uint64_t group = 0U; group < kMockTileCount; ++group) {
            expected_candidates += keysearcher::cmd05::fibre_size(group);
        }
        if (result.candidates_tested != expected_candidates ||
            result.candidates_found != 1U || !candidate_reported ||
            completed_groups != kMockTileCount) {
            std::cerr << "FPGA backend did not recover the mock match\n";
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
