/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * FPGA SearchBackend implementation for protocol-v2 and protocol-v3 UART
 * images. The backend owns one UART exclusively for its lifetime, discovers
 * the protocol and geometry, and retries only idempotent sequence-numbered
 * requests. Protocol v2 reports matching fibres. Protocol v3 reports bounded
 * matching-batch hints, with an overflow flag requiring complete-fibre
 * recovery. CPU verification remains authoritative in both cases.
 */
#include <keysearcher/fpga_backend.hpp>
#include <keysearcher/cpu_search.hpp>

#include "fpga_protocol.hpp"

#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cstring>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace keysearcher {
namespace {

constexpr unsigned kMaximumAttempts = 4U;
constexpr std::chrono::seconds kInformationTimeout{5};
constexpr std::chrono::seconds kTelemetryTimeout{5};
constexpr std::chrono::seconds kSearchTimeout{150};

std::runtime_error system_error(const std::string& operation,
                                const std::string& path)
{
    const int error = errno;
    return std::runtime_error(operation + " " + path + ": " +
                              std::strerror(error));
}

class SerialPort {
public:
    explicit SerialPort(const std::string& path) : path_(path)
    {
        descriptor_ = open(path.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK |
                                             O_CLOEXEC);
        if (descriptor_ < 0) {
            throw system_error("cannot open FPGA UART", path_);
        }
        try {
            claim_exclusive_ownership();
            configure();
        } catch (...) {
            close(descriptor_);
            descriptor_ = -1;
            throw;
        }
    }

    SerialPort(const SerialPort&) = delete;
    SerialPort& operator=(const SerialPort&) = delete;

    ~SerialPort()
    {
        if (descriptor_ >= 0) {
            close(descriptor_);
        }
    }

    void write_frame(const std::vector<std::uint8_t>& frame,
                     std::chrono::steady_clock::time_point deadline)
    {
        std::size_t offset = 0U;
        while (offset < frame.size()) {
            wait_for(POLLOUT, deadline);
            const ssize_t written = write(descriptor_, frame.data() + offset,
                                          frame.size() - offset);
            if (written > 0) {
                offset += static_cast<std::size_t>(written);
            } else if (written < 0 && errno != EINTR && errno != EAGAIN &&
                       errno != EWOULDBLOCK) {
                throw system_error("cannot write FPGA UART", path_);
            }
        }
    }

    std::vector<std::uint8_t> read_frame(
        std::chrono::steady_clock::time_point deadline,
        std::size_t tile_count = 0U)
    {
        for (;;) {
            if (read_byte(deadline) != 0xA5U) {
                continue;
            }
            if (read_byte(deadline) != 0x5AU) {
                continue;
            }
            const std::uint8_t version = read_byte(deadline);
            const std::uint8_t type = read_byte(deadline);
            if (!fpga_protocol::is_supported_version(version)) {
                throw std::runtime_error("FPGA UART returned unsupported protocol " +
                                         std::to_string(version));
            }
            std::size_t frame_size = 0U;
            try {
                frame_size =
                    fpga_protocol::response_size(version, type, tile_count);
            } catch (const std::invalid_argument& error) {
                throw std::runtime_error(
                    "FPGA UART returned an unsupported response: " +
                    std::string(error.what()));
            }
            std::vector<std::uint8_t> frame{0xA5U, 0x5AU, version, type};
            frame.reserve(frame_size);
            while (frame.size() < frame_size) {
                frame.push_back(read_byte(deadline));
            }
            return frame;
        }
    }

    void discard_input()
    {
        if (tcflush(descriptor_, TCIFLUSH) != 0) {
            throw system_error("cannot discard stale FPGA UART input from", path_);
        }
    }

private:
    void claim_exclusive_ownership()
    {
        /* flock prevents another cooperating client from using the same open
         * device. TIOCEXCL additionally makes later opens fail with EBUSY until
         * this backend releases the UART. Keeping the descriptor open for the
         * backend lifetime closes the ownership gaps between benchmark,
         * diagnostics and campaign work. */
        if (flock(descriptor_, LOCK_EX | LOCK_NB) != 0 ||
            ioctl(descriptor_, TIOCEXCL) != 0) {
            throw system_error("cannot claim exclusive FPGA UART", path_);
        }
    }

    void configure()
    {
        termios attributes{};
        if (tcgetattr(descriptor_, &attributes) != 0) {
            throw system_error("cannot read FPGA UART settings for", path_);
        }
        cfmakeraw(&attributes);
        attributes.c_cflag |= CLOCAL | CREAD;
        attributes.c_cflag &= static_cast<tcflag_t>(~CSTOPB);
        if (cfsetispeed(&attributes, B115200) != 0 ||
            cfsetospeed(&attributes, B115200) != 0 ||
            tcsetattr(descriptor_, TCSANOW, &attributes) != 0) {
            throw system_error("cannot configure FPGA UART", path_);
        }
        if (tcflush(descriptor_, TCIOFLUSH) != 0) {
            throw system_error("cannot flush FPGA UART", path_);
        }
    }

    void wait_for(short events, std::chrono::steady_clock::time_point deadline)
    {
        for (;;) {
            const auto remaining = deadline - std::chrono::steady_clock::now();
            if (remaining <= std::chrono::steady_clock::duration::zero()) {
                throw std::runtime_error("timed out waiting for FPGA UART " + path_);
            }
            const auto milliseconds =
                std::chrono::duration_cast<std::chrono::milliseconds>(remaining);
            const int timeout = static_cast<int>(std::min<std::int64_t>(
                milliseconds.count() + 1, 0x7FFFFFFF));
            pollfd descriptor{descriptor_, events, 0};
            const int result = poll(&descriptor, 1U, timeout);
            if (result > 0) {
                if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
                    throw std::runtime_error("FPGA UART disconnected: " + path_);
                }
                if ((descriptor.revents & events) != 0) {
                    return;
                }
            } else if (result == 0) {
                throw std::runtime_error("timed out waiting for FPGA UART " + path_);
            } else if (errno != EINTR) {
                throw system_error("cannot poll FPGA UART", path_);
            }
        }
    }

    std::uint8_t read_byte(std::chrono::steady_clock::time_point deadline)
    {
        for (;;) {
            wait_for(POLLIN, deadline);
            std::uint8_t value = 0U;
            const ssize_t received = read(descriptor_, &value, 1U);
            if (received == 1) {
                return value;
            }
            if (received == 0) {
                throw std::runtime_error("FPGA UART reached end of input: " + path_);
            }
            if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
                throw system_error("cannot read FPGA UART", path_);
            }
        }
    }

    std::string path_;
    int descriptor_ = -1;
};

void require_protocol_version(const std::vector<std::uint8_t>& frame,
                              std::uint8_t expected_version,
                              const char* operation)
{
    if (frame[2] != expected_version) {
        throw std::runtime_error(
            std::string("FPGA ") + operation + " response changed protocol from " +
            std::to_string(expected_version) + " to " +
            std::to_string(frame[2]));
    }
}

fpga_protocol::DeviceInformation discover_information(SerialPort& port)
{
    const std::vector<std::uint8_t> version3_request =
        fpga_protocol::make_information_request(fpga_protocol::kProtocolVersion3);
    const std::vector<std::uint8_t> version2_request =
        fpga_protocol::make_information_request(fpga_protocol::kProtocolVersion2);
    for (unsigned attempt = 1U; attempt <= kMaximumAttempts; ++attempt) {
        try {
            const auto deadline = std::chrono::steady_clock::now() +
                                  kInformationTimeout;
            /* A peer silently ignores a request for another protocol version.
             * Sending both fixed-size discovery requests back-to-back avoids a
             * timeout while remaining unambiguous to either state machine. */
            port.write_frame(version3_request, deadline);
            port.write_frame(version2_request, deadline);
            for (;;) {
                const std::vector<std::uint8_t> frame = port.read_frame(deadline);
                if (frame[3] == 0U) {
                    return fpga_protocol::parse_information_response(frame);
                }
            }
        } catch (const std::invalid_argument&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        } catch (const std::runtime_error&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        }
    }
    throw std::runtime_error("FPGA information request exhausted retries");
}

fpga_protocol::DeviceInformation query_information(
    SerialPort& port, std::uint8_t protocol_version)
{
    const std::vector<std::uint8_t> request =
        fpga_protocol::make_information_request(protocol_version);
    for (unsigned attempt = 1U; attempt <= kMaximumAttempts; ++attempt) {
        try {
            const auto deadline = std::chrono::steady_clock::now() +
                                  kInformationTimeout;
            port.write_frame(request, deadline);
            for (;;) {
                const std::vector<std::uint8_t> frame = port.read_frame(deadline);
                if (frame[3] == 0U) {
                    require_protocol_version(
                        frame, protocol_version, "information");
                    return fpga_protocol::parse_information_response(frame);
                }
            }
        } catch (const std::invalid_argument&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        } catch (const std::runtime_error&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        }
    }
    throw std::runtime_error("FPGA information request exhausted retries");
}

fpga_protocol::TelemetrySnapshot query_telemetry(
    SerialPort& port, const fpga_protocol::DeviceInformation& information)
{
    const std::vector<std::uint8_t> request =
        fpga_protocol::make_telemetry_request(information.protocol_version);
    for (unsigned attempt = 1U; attempt <= kMaximumAttempts; ++attempt) {
        try {
            const auto deadline = std::chrono::steady_clock::now() +
                                  kTelemetryTimeout;
            port.write_frame(request, deadline);
            for (;;) {
                const std::vector<std::uint8_t> frame =
                    port.read_frame(deadline, information.tile_count);
                if (frame[3] == 2U) {
                    require_protocol_version(
                        frame, information.protocol_version, "telemetry");
                    return fpga_protocol::parse_telemetry_response(frame);
                }
            }
        } catch (const std::invalid_argument&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        } catch (const std::runtime_error&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        }
    }
    throw std::runtime_error("FPGA telemetry request exhausted retries");
}

void validate_information(const fpga_protocol::DeviceInformation& information)
{
    const bool supported_tile_count =
        information.tile_count > 0U &&
        information.tile_count <= fpga_protocol::kMaximumTileCount;
    // Both protocols report the total lane count independently from the tile
    // count. Images may change the uniform number of lanes in each tile
    // without changing request framing, which contains one fibre descriptor
    // per tile. Reject only geometries which cannot describe equal tiles.
    const bool supported_lane_count =
        supported_tile_count && information.lane_count > 0U &&
        information.lane_count % information.tile_count == 0U;
    if (!supported_lane_count) {
        throw std::runtime_error(
            "FPGA image has incompatible geometry: " +
            std::to_string(information.tile_count) + " tiles, " +
            std::to_string(information.lane_count) + " lanes");
    }
    const std::uint32_t required_features =
        kFpgaBaseRequiredFeatures |
        (information.protocol_version == fpga_protocol::kProtocolVersion3
             ? kFpgaFeatureMatchBatch
             : 0U);
    if ((information.features & required_features) != required_features) {
        std::ostringstream message;
        message << "FPGA image lacks required protocol features: 0x" << std::hex
                << information.features;
        throw std::runtime_error(message.str());
    }
    if (information.slow_clock_hz == 0U || information.fast_clock_hz == 0U) {
        throw std::runtime_error("FPGA image reported an invalid clock frequency");
    }
}

bool has_same_capabilities(
    const fpga_protocol::DeviceInformation& left,
    const fpga_protocol::DeviceInformation& right)
{
    return left.protocol_version == right.protocol_version &&
           left.build_id == right.build_id &&
           left.tile_count == right.tile_count &&
           left.lane_count == right.lane_count &&
           left.slow_clock_hz == right.slow_clock_hz &&
           left.fast_clock_hz == right.fast_clock_hz &&
           left.features == right.features;
}

fpga_protocol::SearchResponse exchange_search(
    SerialPort& port, const std::vector<std::uint8_t>& request,
    const fpga_protocol::DeviceInformation& information,
    std::uint32_t expected_sequence, std::uint8_t expected_mask)
{
    for (unsigned attempt = 1U; attempt <= kMaximumAttempts; ++attempt) {
        try {
            const auto deadline = std::chrono::steady_clock::now() + kSearchTimeout;
            port.write_frame(request, deadline);
            for (;;) {
                const std::vector<std::uint8_t> frame =
                    port.read_frame(deadline, information.tile_count);
                if (frame[3] != 1U) {
                    continue;
                }
                require_protocol_version(
                    frame, information.protocol_version, "search");
                const fpga_protocol::SearchResponse response =
                    fpga_protocol::parse_search_response(
                        frame, information.tile_count);
                if (response.sequence != expected_sequence) {
                    continue;
                }
                if (response.active_mask != expected_mask) {
                    throw std::runtime_error(
                        "FPGA response active mask does not match request");
                }
                if (response.status == 0U) {
                    return response;
                }
                if ((response.status & ~0x0005U) != 0U) {
                    std::ostringstream message;
                    message << "FPGA rejected a valid request with status 0x"
                            << std::hex << response.status;
                    throw std::runtime_error(message.str());
                }
                break;
            }
        } catch (const std::invalid_argument&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        } catch (const std::runtime_error&) {
            if (attempt == kMaximumAttempts) {
                throw;
            }
            port.discard_input();
        }
    }
    throw std::runtime_error("FPGA search request exhausted retries");
}

std::uint64_t recover_fibre_candidates(
    std::uint64_t group, const cmd05::Output& target,
    const CandidateCallback& candidate_callback)
{
    const unsigned available_threads = std::thread::hardware_concurrency();
    const unsigned thread_count = available_threads == 0U ? 1U : available_threads;
    const SearchResult recovery = search_fibre_cpu(
        group, target, candidate_callback, thread_count);
    if (recovery.candidates_tested != cmd05::fibre_size(group)) {
        throw std::runtime_error(
            "software did not exhaust the matching FPGA fibre");
    }
    if (recovery.candidates_found == 0U) {
        throw std::runtime_error(
            "FPGA reported a matching fibre but software found no candidate");
    }
    return recovery.candidates_found;
}

std::uint64_t recover_candidate_batch(
    std::uint64_t group, std::uint32_t first_ordinal,
    std::uint32_t candidate_count, const cmd05::Output& target,
    const CandidateCallback& candidate_callback)
{
    /* A non-overflow protocol-v3 result narrows CPU work but never supplies a
     * trusted key. Enumerate the complete reported lane batch and scalar-check
     * every candidate so several target collisions in one batch are retained. */
    std::uint64_t candidates_found = 0U;
    const std::uint32_t end_ordinal = first_ordinal + candidate_count;
    for (std::uint32_t ordinal = first_ordinal; ordinal < end_ordinal;
         ++ordinal) {
        const cmd05::Key candidate = cmd05::key_for_ordinal(group, ordinal);
        if (!cmd05::verifies(candidate, target)) {
            continue;
        }
        ++candidates_found;
        if (candidate_callback) {
            candidate_callback(candidate);
        }
    }
    if (candidates_found == 0U) {
        throw std::runtime_error(
            "FPGA reported a matching batch but software found no candidate");
    }
    return candidates_found;
}

std::string hexadecimal(std::uint32_t value)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::setw(8) << value;
    return output.str();
}

class FpgaUartBackend final : public FpgaBackend {
public:
    explicit FpgaUartBackend(
        std::string device_path,
        std::optional<std::size_t> configured_maximum_active_tiles)
        : port_(device_path)
    {
        information_ = discover_information(port_);
        validate_information(information_);
        // Frames always retain the discovered physical descriptor count. Only
        // the number of populated descriptors and active-mask bits is capped.
        // Clamping lets one deployment policy remain safe with smaller images.
        maximum_active_tiles_ = std::min<std::size_t>(
            configured_maximum_active_tiles.value_or(information_.tile_count),
            information_.tile_count);
        backend_version_ = "fpga-uart-v" +
                           std::to_string(information_.protocol_version) +
                           ".build-" +
                           hexadecimal(information_.build_id);
        configuration_fingerprint_ =
            backend_version_ + ".tiles-" +
            std::to_string(information_.tile_count) + ".active-tiles-" +
            std::to_string(maximum_active_tiles_) + ".lanes-" +
            std::to_string(information_.lane_count) + ".clocks-" +
            std::to_string(information_.slow_clock_hz) + "-" +
            std::to_string(information_.fast_clock_hz) + ".features-" +
            hexadecimal(information_.features);
    }

    std::string_view kind() const noexcept override
    {
        return "fpga";
    }

    std::string_view backend_version() const noexcept override
    {
        return backend_version_;
    }

    std::string_view configuration_fingerprint() const noexcept override
    {
        return configuration_fingerprint_;
    }

    FpgaCapabilities capabilities() const noexcept override
    {
        return FpgaCapabilities{
            information_.protocol_version,
            information_.build_id,
            information_.tile_count,
            maximum_active_tiles_,
            information_.lane_count,
            information_.slow_clock_hz,
            information_.fast_clock_hz,
            information_.features,
        };
    }

    std::uint64_t benchmark() const override
    {
        constexpr std::uint64_t kBenchmarkFirstGroup = 0x12F684C26ULL;
        const cmd05::Output unlikely_target{0xFFU, 0xFFU, 0xFFU, 0xFFU,
                                            0xFFU, 0xFFU, 0xFFU, 0xFFU};
        const auto start = std::chrono::steady_clock::now();
        const SearchResult result = search(
            kBenchmarkFirstGroup,
            kBenchmarkFirstGroup + maximum_active_tiles_, unlikely_target,
            {}, {}, {});
        const auto nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - start)
                                     .count();
        if (nanoseconds <= 0) {
            throw std::runtime_error("FPGA benchmark clock did not advance");
        }
        const std::uint64_t rate =
            result.candidates_tested * 1000000000ULL /
            static_cast<std::uint64_t>(nanoseconds);
        return rate == 0U ? 1U : rate;
    }

    std::optional<FpgaTelemetry> telemetry() const override
    {
        if ((information_.features & kFpgaFeatureTelemetry) == 0U) {
            return std::nullopt;
        }
        const fpga_protocol::TelemetrySnapshot snapshot =
            query_telemetry(port_, information_);
        return FpgaTelemetry{
            snapshot.status,
            snapshot.temperature_raw,
            snapshot.vccint_raw,
            snapshot.vccaux_raw,
            snapshot.sample_counter,
            fpga_protocol::telemetry_temperature_celsius(
                snapshot.temperature_raw),
            fpga_protocol::telemetry_supply_volts(snapshot.vccint_raw),
            fpga_protocol::telemetry_supply_volts(snapshot.vccaux_raw),
        };
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback&) const override
    {
        if (end_group < first_group || end_group > cmd05::kCanonicalGroupCount) {
            throw std::out_of_range("FPGA search fibre interval is invalid");
        }
        validate_current_information();

        SearchResult result{};
        for (std::uint64_t batch_first = first_group; batch_first < end_group;) {
            if (batch_first != first_group) {
                validate_current_information();
            }
            const std::size_t group_count = static_cast<std::size_t>(
                std::min<std::uint64_t>(end_group - batch_first,
                                        maximum_active_tiles_));
            std::vector<std::uint64_t> groups(group_count);
            for (std::size_t tile = 0U; tile < group_count; ++tile) {
                groups[tile] = batch_first + tile;
            }
            const std::uint32_t sequence = take_sequence();
            const std::vector<std::uint8_t> request =
                fpga_protocol::make_search_request(
                    groups, information_.tile_count, sequence,
                    information_.protocol_version, target);
            const std::uint8_t active_mask =
                static_cast<std::uint8_t>((1U << group_count) - 1U);
            const fpga_protocol::SearchResponse response = exchange_search(
                port_, request, information_, sequence, active_mask);
            const std::vector<fpga_protocol::VerificationInterval> intervals =
                fpga_protocol::verification_intervals(
                    groups, information_, response);

            for (std::size_t tile = 0U; tile < group_count; ++tile) {
                const std::uint64_t group = groups[tile];
                result.candidates_tested += cmd05::fibre_size(group);
            }
            for (const fpga_protocol::VerificationInterval& interval :
                 intervals) {
                if (interval.exhaustive) {
                    result.candidates_found += recover_fibre_candidates(
                        interval.group, target, candidate_callback);
                } else {
                    result.candidates_found += recover_candidate_batch(
                        interval.group, interval.first_ordinal,
                        interval.candidate_count, target, candidate_callback);
                }
            }
            batch_first += group_count;
            if (progress_callback) {
                progress_callback(batch_first - first_group);
            }
        }
        return result;
    }

private:
    void validate_current_information() const
    {
        const fpga_protocol::DeviceInformation current_information =
            query_information(port_, information_.protocol_version);
        validate_information(current_information);
        if (!has_same_capabilities(current_information, information_)) {
            throw std::runtime_error(
                "FPGA capabilities changed after executor registration");
        }
    }

    std::uint32_t take_sequence() const noexcept
    {
        const std::uint32_t sequence = next_sequence_;
        ++next_sequence_;
        if (next_sequence_ == 0U) {
            next_sequence_ = 1U;
        }
        return sequence;
    }

    // SearchBackend exposes const operations, while this backend owns one
    // stateful serial session. Worker orchestration calls it sequentially.
    mutable SerialPort port_;
    mutable std::uint32_t next_sequence_ = 1U;
    fpga_protocol::DeviceInformation information_{};
    std::size_t maximum_active_tiles_ = 0U;
    std::string backend_version_;
    std::string configuration_fingerprint_;
};

}  // namespace

std::string describe_fpga_features(std::uint32_t features)
{
    struct FeatureName {
        std::uint32_t mask;
        std::string_view name;
    };
    static constexpr FeatureName kFeatureNames[]{
        {kFpgaFeatureRuntimeTarget, "runtime target"},
        {kFpgaFeatureCrcProtection, "CRC-16 protection"},
        {kFpgaFeatureActiveTileMask, "active-tile mask"},
        {kFpgaFeatureTileMatchBitmap, "tile match bitmap"},
        {kFpgaFeatureSequenceNumbers, "sequence numbers"},
        {kFpgaFeatureTelemetry, "telemetry"},
        {kFpgaFeatureMatchBatch, "matching-batch reporting"},
    };

    std::ostringstream output;
    bool needs_separator = false;
    for (const FeatureName& feature : kFeatureNames) {
        if ((features & feature.mask) == 0U) {
            continue;
        }
        if (needs_separator) {
            output << ", ";
        }
        output << feature.name;
        needs_separator = true;
    }
    const std::uint32_t unknown_features = features & ~kFpgaKnownFeatures;
    if (unknown_features != 0U) {
        if (needs_separator) {
            output << ", ";
        }
        output << "unknown bits 0x" << hexadecimal(unknown_features);
        needs_separator = true;
    }
    return needs_separator ? output.str() : "none";
}

std::unique_ptr<FpgaBackend> make_fpga_uart_backend(
    std::string operator_name, std::string device_path,
    std::optional<std::size_t> maximum_active_tiles)
{
    if (operator_name.empty()) {
        throw std::invalid_argument("FPGA operator name must not be empty");
    }
    if (device_path.empty()) {
        throw std::invalid_argument("FPGA UART path must not be empty");
    }
    if (maximum_active_tiles &&
        (*maximum_active_tiles == 0U ||
         *maximum_active_tiles > kMaximumFpgaTileCount)) {
        throw std::invalid_argument(
            "FPGA max-tiles must be between one and eight");
    }
    return std::make_unique<FpgaUartBackend>(
        std::move(device_path), maximum_active_tiles);
}

}  // namespace keysearcher
