/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * C++ interface to the native Metal engine. Objective-C types are hidden by
 * the implementation so discovery and provider ABI translation stay portable.
 */
#pragma once

#include <keysearcher/cmd05.hpp>

#include "performance_variants.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher::metal_backend {

inline constexpr std::string_view kProviderName = "metal";
inline constexpr std::string_view kProviderVersion = "metal-bitslice-v2";

struct DeviceInfo {
    std::uint32_t provider_index;
    std::string stable_id;
    std::string display_name;
    std::uint32_t apple_family;
};

struct DiscoveryResult {
    std::vector<DeviceInfo> devices;
    std::vector<std::string> warnings;
};

struct SearchResult {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

struct PerformanceSample {
    /* Wall time covers scheduling, command submission and result handling;
     * device time is the sum of completed Metal command-buffer intervals. */
    std::uint64_t candidates_tested;
    std::uint64_t wall_time_nanoseconds;
    std::uint64_t device_time_nanoseconds;
    std::uint32_t launch_count;
};

using CandidateCallback = std::function<bool(const cmd05::Key&)>;
using ProgressCallback = std::function<bool(std::uint64_t)>;
using BatchCallback = std::function<bool()>;

class CallbackFailure final : public std::runtime_error {
public:
    explicit CallbackFailure(std::string operation)
        : std::runtime_error(std::move(operation) + " callback failed") {}
};

DiscoveryResult discover_devices();

class MetalEngine {
public:
    explicit MetalEngine(std::uint32_t provider_index);
    /* Offline experiments use an explicit policy. Campaign construction calls
     * the production-only overload above and cannot select these variants. */
    MetalEngine(std::uint32_t provider_index,
                const PerformanceVariant& variant);
    ~MetalEngine();
    MetalEngine(const MetalEngine&) = delete;
    MetalEngine& operator=(const MetalEngine&) = delete;

    std::string_view configuration_fingerprint() const noexcept;
    std::uint64_t benchmark();
    /* Run the fixed evidence workload and retain both host and GPU timing. */
    PerformanceSample capture_performance_sample();
    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback& batch_callback);

private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

}  // namespace keysearcher::metal_backend
