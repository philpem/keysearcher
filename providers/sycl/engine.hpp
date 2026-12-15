/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Intel SYCL provider engine interface. Vendor runtime objects are hidden in
 * the implementation so the C ABI translation layer remains ordinary C++ and
 * no SYCL type or exception crosses the provider boundary.
 */
#pragma once

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace keysearcher::sycl_provider {

inline constexpr std::string_view kProviderName = "sycl";
inline constexpr std::string_view kProviderVersion = "sycl-bitslice-v1";

struct DeviceInfo {
    std::uint32_t provider_index;
    std::string stable_id;
    std::string display_name;
};

struct DiscoveryResult {
    std::vector<DeviceInfo> devices;
    std::vector<std::string> warnings;
};

struct SearchResult {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

using CandidateCallback = std::function<bool(const cmd05::Key&)>;
using ProgressCallback = std::function<bool(std::uint64_t)>;
using BatchCallback = std::function<bool()>;

class CallbackFailure final : public std::runtime_error {
public:
    explicit CallbackFailure(std::string operation)
        : std::runtime_error(std::move(operation) + " callback failed")
    {
    }
};

DiscoveryResult discover_devices();

class SyclBackend {
public:
    explicit SyclBackend(std::uint32_t provider_index);
    ~SyclBackend();
    SyclBackend(const SyclBackend&) = delete;
    SyclBackend& operator=(const SyclBackend&) = delete;

    std::string_view configuration_fingerprint() const noexcept;
    std::uint64_t benchmark();
    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback& batch_callback);

private:
    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

}  // namespace keysearcher::sycl_provider
