/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Validate and adapt provider-owned GPU devices. All buffers passed to a
 * provider are bounded and caller-owned. Candidate bytes, result counts and
 * checkpoint progress are independently checked before crossing into worker
 * state. Callback exceptions are captured on the host side and rethrown only
 * after control returns across the C boundary.
 */
#include "gpu_provider_adapter.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace keysearcher {
namespace {

constexpr std::size_t kErrorCapacity = 512U;
constexpr std::uint32_t kMaximumProviderDevices = 256U;

std::string bounded_string(const char* value, std::size_t capacity,
                           std::string_view field)
{
    if (value == nullptr) {
        throw std::runtime_error(std::string(field) + " is null");
    }
    const void* terminator = std::memchr(value, '\0', capacity);
    if (terminator == nullptr) {
        throw std::runtime_error(std::string(field) + " is not NUL-terminated");
    }
    return std::string(value);
}

std::string provider_error(const std::array<char, kErrorCapacity>& error,
                           std::string_view operation,
                           keysearcher_gpu_status status)
{
    const std::string detail = bounded_string(
        error.data(), error.size(), "provider error buffer");
    if (detail.empty()) {
        return std::string(operation) + " failed (provider_status=" +
               std::to_string(status) + ") without a diagnostic";
    }
    return std::string(operation) + " failed (provider_status=" +
           std::to_string(status) + "): " + detail;
}

struct CallbackContext {
    const CandidateCallback* candidate;
    const ProgressCallback* progress;
    const cmd05::Output* target;
    std::uint64_t maximum_candidates;
    std::uint64_t maximum_groups;
    std::vector<cmd05::Key> validated_candidates;
    std::uint64_t last_progress = 0U;
    std::exception_ptr exception;
};

keysearcher_gpu_status forward_candidate(
    void* opaque, const uint8_t candidate_bytes[7]) noexcept
{
    auto& context = *static_cast<CallbackContext*>(opaque);
    try {
        if (context.exception) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        if (candidate_bytes == nullptr) {
            throw std::runtime_error("GPU provider returned a null candidate");
        }
        cmd05::Key candidate{};
        std::copy_n(candidate_bytes, candidate.size(), candidate.begin());
        if (!cmd05::verifies(candidate, *context.target)) {
            throw std::runtime_error(
                "GPU provider returned a candidate rejected by the reference verifier");
        }
        if (static_cast<std::uint64_t>(context.validated_candidates.size()) >=
            context.maximum_candidates) {
            throw std::runtime_error(
                "GPU provider returned more candidates than the search interval contains");
        }
        if (std::find(context.validated_candidates.begin(),
                      context.validated_candidates.end(), candidate) !=
            context.validated_candidates.end()) {
            throw std::runtime_error(
                "GPU provider returned a duplicate candidate");
        }
        context.validated_candidates.push_back(candidate);
        (*context.candidate)(candidate);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (...) {
        context.exception = std::current_exception();
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
}

keysearcher_gpu_status forward_progress(
    void* opaque, uint64_t groups_completed) noexcept
{
    auto& context = *static_cast<CallbackContext*>(opaque);
    try {
        if (context.exception) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        if (groups_completed <= context.last_progress ||
            groups_completed > context.maximum_groups) {
            throw std::runtime_error(
                "GPU provider progress is not strictly increasing or exceeds "
                "the search interval");
        }
        (*context.progress)(groups_completed);
        context.last_progress = groups_completed;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (...) {
        context.exception = std::current_exception();
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
}

class ProviderBackend final : public SearchBackend {
public:
    ProviderBackend(const keysearcher_gpu_provider_v1& provider,
                    unsigned device_index,
                    std::shared_ptr<void> library_lifetime = {})
        : library_lifetime_(std::move(library_lifetime)), provider_(provider)
    {
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = provider_.create_device(
            device_index, &handle_, error.data(), error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK || handle_ == nullptr) {
            throw std::runtime_error(
                provider_error(error, "create GPU device", status));
        }
        try {
            std::array<char, KEYSEARCHER_GPU_VERSION_CAPACITY> fingerprint{};
            error.fill('\0');
            const keysearcher_gpu_status fingerprint_status =
                provider_.configuration_fingerprint(
                    handle_, fingerprint.data(), fingerprint.size(), error.data(),
                    error.size());
            if (fingerprint_status != KEYSEARCHER_GPU_STATUS_OK) {
                throw std::runtime_error(provider_error(
                    error, "read GPU configuration fingerprint",
                    fingerprint_status));
            }
            configuration_fingerprint_ = bounded_string(
                fingerprint.data(), fingerprint.size(),
                "configuration fingerprint");
        } catch (...) {
            provider_.destroy_device(handle_);
            handle_ = nullptr;
            throw;
        }
    }

    ~ProviderBackend() override
    {
        if (handle_ != nullptr) {
            provider_.destroy_device(handle_);
        }
    }

    std::string_view kind() const noexcept override
    {
        return provider_name_;
    }

    std::string_view backend_version() const noexcept override
    {
        return provider_version_;
    }

    std::string_view configuration_fingerprint() const noexcept override
    {
        return configuration_fingerprint_;
    }

    std::uint64_t benchmark() const override
    {
        std::array<char, kErrorCapacity> error{};
        std::uint64_t rate = 0U;
        const keysearcher_gpu_status status = provider_.benchmark(
            handle_, &rate, error.data(), error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK || rate == 0U) {
            throw std::runtime_error(
                provider_error(error, "benchmark GPU device", status));
        }
        return rate;
    }

    SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const cmd05::Output& target,
        const CandidateCallback& candidate_callback,
        const ProgressCallback& progress_callback) const override
    {
        const std::uint64_t expected_candidates =
            cmd05::candidate_count(first_group, end_group);
        keysearcher_gpu_search_request_v1 request{};
        request.struct_size = sizeof(request);
        request.first_group = first_group;
        request.end_group = end_group;
        std::copy(target.begin(), target.end(), request.target);
        CallbackContext context{
            &candidate_callback,
            &progress_callback,
            &target,
            expected_candidates,
            end_group - first_group,
            {},
            0U,
            nullptr,
        };
        keysearcher_gpu_callbacks_v1 callbacks{};
        callbacks.struct_size = sizeof(callbacks);
        callbacks.context = &context;
        callbacks.candidate = forward_candidate;
        callbacks.progress = progress_callback ? forward_progress : nullptr;
        keysearcher_gpu_search_result_v1 result{};
        result.struct_size = sizeof(result);
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = provider_.search(
            handle_, &request, &callbacks, &result, error.data(), error.size());
        if (context.exception) {
            std::rethrow_exception(context.exception);
        }
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            throw std::runtime_error(
                provider_error(error, "search GPU interval", status));
        }
        if (result.candidates_tested != expected_candidates) {
            throw std::runtime_error(
                "GPU provider candidate count disagrees with canonical arithmetic");
        }
        if (result.candidates_found != static_cast<std::uint64_t>(
                                           context.validated_candidates.size())) {
            throw std::runtime_error(
                "GPU provider match count disagrees with validated callbacks");
        }
        return SearchResult{result.candidates_tested, result.candidates_found};
    }

    void set_identity()
    {
        provider_name_ = bounded_string(
            provider_.provider_name, KEYSEARCHER_GPU_VERSION_CAPACITY,
            "provider name");
        provider_version_ = bounded_string(
            provider_.provider_version, KEYSEARCHER_GPU_VERSION_CAPACITY,
            "provider version");
    }

private:
    /* Declared first so it is destroyed last, after all provider function
     * pointers and the provider-owned device handle are no longer usable. */
    std::shared_ptr<void> library_lifetime_;
    keysearcher_gpu_provider_v1 provider_;
    void* handle_ = nullptr;
    std::string provider_name_;
    std::string provider_version_;
    std::string configuration_fingerprint_;
};

}  // namespace

void validate_gpu_provider(const keysearcher_gpu_provider_v1& provider)
{
    if (provider.struct_size < sizeof(provider) ||
        provider.abi_version != KEYSEARCHER_GPU_PROVIDER_ABI_V1 ||
        provider.enumerate_device == nullptr || provider.create_device == nullptr ||
        provider.destroy_device == nullptr ||
        provider.configuration_fingerprint == nullptr ||
        provider.benchmark == nullptr || provider.search == nullptr) {
        throw std::runtime_error("GPU provider returned an incomplete ABI v1 table");
    }
    (void)bounded_string(provider.provider_name,
                         KEYSEARCHER_GPU_VERSION_CAPACITY, "provider name");
    (void)bounded_string(provider.provider_version,
                         KEYSEARCHER_GPU_VERSION_CAPACITY, "provider version");
}

ProviderDiscoveryResult discover_provider_devices(
    const keysearcher_gpu_provider_v1& provider)
{
    validate_gpu_provider(provider);
    ProviderDiscoveryResult discovery;
    for (std::uint32_t ordinal = 0U; ordinal < kMaximumProviderDevices; ++ordinal) {
        keysearcher_gpu_device_info_v1 device{};
        device.struct_size = sizeof(device);
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = provider.enumerate_device(
            ordinal, &device, error.data(), error.size());
        if (status == KEYSEARCHER_GPU_STATUS_END) {
            break;
        }
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            discovery.warnings.push_back(
                provider_error(error, "enumerate GPU device " +
                                          std::to_string(ordinal), status));
            break;
        }
        discovery.devices.push_back(ProviderDeviceInfo{
            device.provider_device_index,
            bounded_string(device.stable_id, sizeof(device.stable_id),
                           "GPU stable ID"),
            bounded_string(device.display_name, sizeof(device.display_name),
                           "GPU display name"),
            device.compute_major,
            device.compute_minor,
        });
    }
    if (discovery.devices.size() == kMaximumProviderDevices) {
        discovery.warnings.push_back(
            "GPU provider reached the 256-device enumeration safety limit");
    }
    return discovery;
}

ProviderDiscoveryResult discover_provider_devices(
    const GpuProviderInstance& provider)
{
    return discover_provider_devices(provider.table);
}

std::unique_ptr<SearchBackend> make_provider_backend(
    const keysearcher_gpu_provider_v1& provider, unsigned device_index)
{
    validate_gpu_provider(provider);
    auto backend = std::make_unique<ProviderBackend>(provider, device_index);
    backend->set_identity();
    return backend;
}

std::unique_ptr<SearchBackend> make_provider_backend(
    const GpuProviderInstance& provider, unsigned device_index)
{
    validate_gpu_provider(provider.table);
    auto backend = std::make_unique<ProviderBackend>(
        provider.table, device_index, provider.library_lifetime);
    backend->set_identity();
    return backend;
}

}  // namespace keysearcher
