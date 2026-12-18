/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * C ABI translation for the Intel SYCL provider. All exceptions, allocations
 * and callback objects are contained here; the worker receives only fixed-size
 * ABI records, status values and an opaque provider-owned device handle.
 */
#include "engine.hpp"

#include <keysearcher/gpu_provider.h>
#include <keysearcher/gpu_performance_provider.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>
#include <string_view>

namespace {

bool copy_output(char* destination, std::size_t capacity,
                 std::string_view value)
{
    if (destination == nullptr || capacity == 0U || value.size() >= capacity) {
        return false;
    }
    std::memcpy(destination, value.data(), value.size());
    destination[value.size()] = '\0';
    return true;
}

void write_error(char* destination, std::size_t capacity,
                 std::string_view value)
{
    if (destination == nullptr || capacity == 0U) {
        return;
    }
    const std::size_t count = std::min(capacity - 1U, value.size());
    std::memcpy(destination, value.data(), count);
    destination[count] = '\0';
}

class CandidateForwarder {
public:
    explicit CandidateForwarder(const keysearcher_gpu_callbacks_v2& callbacks)
        : callbacks_(callbacks)
    {
    }

    bool operator()(const keysearcher::cmd05::Key& candidate) const
    {
        return callbacks_.candidate(callbacks_.context, candidate.data()) ==
               KEYSEARCHER_GPU_STATUS_OK;
    }

private:
    const keysearcher_gpu_callbacks_v2& callbacks_;
};

class ProgressForwarder {
public:
    explicit ProgressForwarder(const keysearcher_gpu_callbacks_v2& callbacks)
        : callbacks_(callbacks)
    {
    }

    bool operator()(std::uint64_t groups_completed) const
    {
        return callbacks_.progress(callbacks_.context, groups_completed) ==
               KEYSEARCHER_GPU_STATUS_OK;
    }

private:
    const keysearcher_gpu_callbacks_v2& callbacks_;
};

class BatchForwarder {
public:
    explicit BatchForwarder(const keysearcher_gpu_callbacks_v2& callbacks)
        : callbacks_(callbacks)
    {
    }

    bool operator()() const
    {
        return callbacks_.batch_complete(callbacks_.context) ==
               KEYSEARCHER_GPU_STATUS_OK;
    }

private:
    const keysearcher_gpu_callbacks_v2& callbacks_;
};

keysearcher_gpu_status enumerate_device(
    std::uint32_t ordinal, keysearcher_gpu_device_info_v1* output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity, "invalid SYCL device output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const keysearcher::sycl_provider::DiscoveryResult discovery =
            keysearcher::sycl_provider::discover_devices();
        if (ordinal >= discovery.devices.size()) {
            if (!discovery.warnings.empty()) {
                write_error(error, error_capacity, discovery.warnings.front());
                return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
            }
            return KEYSEARCHER_GPU_STATUS_END;
        }
        const keysearcher::sycl_provider::DeviceInfo& device =
            discovery.devices[ordinal];
        if (!copy_output(output->stable_id, sizeof(output->stable_id),
                         device.stable_id) ||
            !copy_output(output->display_name, sizeof(output->display_name),
                         device.display_name)) {
            write_error(error, error_capacity,
                        "SYCL device identity exceeds ABI capacity");
            return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
        }
        output->provider_device_index = device.provider_index;
        output->compute_major = 0U;
        output->compute_minor = 0U;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    } catch (...) {
        write_error(error, error_capacity, "unknown SYCL discovery failure");
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status create_device(
    std::uint32_t device_index, void** output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr) {
        write_error(error, error_capacity, "SYCL device handle output is null");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *output = nullptr;
    try {
        *output = new keysearcher::sycl_provider::SyclBackend(device_index);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    } catch (...) {
        write_error(error, error_capacity, "unknown SYCL device creation failure");
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status enumerate_performance_variant(
    std::uint32_t device_index, std::uint32_t ordinal,
    keysearcher_gpu_performance_variant_v1* output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity,
                    "invalid SYCL performance variant output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const keysearcher::sycl_provider::DiscoveryResult discovery =
            keysearcher::sycl_provider::discover_devices();
        if (device_index >= discovery.devices.size()) {
            write_error(error, error_capacity,
                        "SYCL provider device index is invalid");
            return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
        }
        const auto& variants =
            keysearcher::sycl_provider::performance_variants();
        if (ordinal >= variants.size()) {
            return KEYSEARCHER_GPU_STATUS_END;
        }
        const keysearcher::sycl_provider::PerformanceVariant& variant =
            variants[ordinal];
        if (!copy_output(output->id, sizeof(output->id), variant.id) ||
            !copy_output(output->display_name, sizeof(output->display_name),
                         variant.display_name)) {
            write_error(error, error_capacity,
                        "SYCL performance variant exceeds ABI capacity");
            return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
        }
        output->flags = variant.production
            ? KEYSEARCHER_GPU_PERFORMANCE_VARIANT_PRODUCTION : 0U;
        output->work_group_size = variant.work_group_size;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    } catch (...) {
        write_error(error, error_capacity,
                    "unknown SYCL performance variant enumeration failure");
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status create_performance_variant_device(
    std::uint32_t device_index, const char* variant_id, void** output,
    char* error, std::size_t error_capacity)
{
    if (variant_id == nullptr || output == nullptr) {
        write_error(error, error_capacity,
                    "invalid SYCL performance variant device request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *output = nullptr;
    const keysearcher::sycl_provider::PerformanceVariant* variant =
        keysearcher::sycl_provider::find_performance_variant(variant_id);
    if (variant == nullptr) {
        write_error(error, error_capacity,
                    "unknown SYCL performance variant ID");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        *output = new keysearcher::sycl_provider::SyclBackend(
            device_index, variant->kernel);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    } catch (...) {
        write_error(error, error_capacity,
                    "unknown SYCL performance variant creation failure");
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

void destroy_device(void* handle) noexcept
{
    delete static_cast<keysearcher::sycl_provider::SyclBackend*>(handle);
}

keysearcher_gpu_status configuration_fingerprint(
    void* handle, char* output, std::size_t output_capacity,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr ||
        !copy_output(
            output, output_capacity,
            static_cast<keysearcher::sycl_provider::SyclBackend*>(handle)
                ->configuration_fingerprint())) {
        write_error(error, error_capacity, "invalid SYCL fingerprint output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status benchmark_device(
    void* handle, std::uint64_t* rate,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || rate == nullptr) {
        write_error(error, error_capacity, "invalid SYCL benchmark output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        *rate = static_cast<keysearcher::sycl_provider::SyclBackend*>(handle)
                    ->benchmark();
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    } catch (...) {
        write_error(error, error_capacity, "unknown SYCL benchmark failure");
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status search_device(
    void* handle, const keysearcher_gpu_search_request_v1* request,
    const keysearcher_gpu_callbacks_v2* callbacks,
    keysearcher_gpu_search_result_v1* result,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || request == nullptr || callbacks == nullptr ||
        result == nullptr || request->struct_size < sizeof(*request) ||
        callbacks->struct_size < sizeof(*callbacks) ||
        result->struct_size < sizeof(*result) || callbacks->candidate == nullptr) {
        write_error(error, error_capacity, "invalid SYCL search request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        keysearcher::cmd05::Output target{};
        std::copy_n(request->target, target.size(), target.begin());
        const keysearcher::sycl_provider::CandidateCallback candidate =
            CandidateForwarder(*callbacks);
        const keysearcher::sycl_provider::ProgressCallback progress =
            callbacks->progress == nullptr
                ? keysearcher::sycl_provider::ProgressCallback{}
                : keysearcher::sycl_provider::ProgressCallback(
                      ProgressForwarder(*callbacks));
        const keysearcher::sycl_provider::BatchCallback batch =
            callbacks->batch_complete == nullptr
                ? keysearcher::sycl_provider::BatchCallback{}
                : keysearcher::sycl_provider::BatchCallback(
                      BatchForwarder(*callbacks));
        const keysearcher::sycl_provider::SearchResult backend_result =
            static_cast<keysearcher::sycl_provider::SyclBackend*>(handle)
                ->search(request->first_group, request->end_group, target,
                         candidate, progress, batch);
        result->candidates_tested = backend_result.candidates_tested;
        result->candidates_found = backend_result.candidates_found;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const keysearcher::sycl_provider::CallbackFailure& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    } catch (...) {
        write_error(error, error_capacity, "unknown SYCL search failure");
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status telemetry_device(
    void*, keysearcher_gpu_telemetry_v2* telemetry,
    char* error, std::size_t error_capacity)
{
    if (telemetry == nullptr || telemetry->struct_size < sizeof(*telemetry)) {
        write_error(error, error_capacity, "invalid SYCL telemetry output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    telemetry->available_fields = 0U;
    return KEYSEARCHER_GPU_STATUS_END;
}

}  // namespace

extern "C" __attribute__((visibility("default")))
keysearcher_gpu_status keysearcher_gpu_provider_query(
    std::uint32_t requested_abi, keysearcher_gpu_provider_v2* provider,
    std::size_t table_size, char* error, std::size_t error_capacity)
{
    if (requested_abi != KEYSEARCHER_GPU_PROVIDER_ABI_V2 || provider == nullptr ||
        table_size < sizeof(*provider)) {
        write_error(error, error_capacity,
                    "SYCL provider does not support requested ABI");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *provider = keysearcher_gpu_provider_v2{
        sizeof(*provider), KEYSEARCHER_GPU_PROVIDER_ABI_V2,
        "sycl", "sycl-bitslice-v1", enumerate_device, create_device,
        destroy_device, configuration_fingerprint, benchmark_device,
        search_device, telemetry_device,
    };
    return KEYSEARCHER_GPU_STATUS_OK;
}

extern "C" __attribute__((visibility("default")))
keysearcher_gpu_status keysearcher_gpu_performance_provider_query(
    std::uint32_t requested_abi, void* provider_output,
    std::size_t table_size, char* error, std::size_t error_capacity)
{
    auto* provider =
        static_cast<keysearcher_gpu_performance_provider_v1*>(provider_output);
    if (requested_abi != KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 ||
        provider == nullptr || table_size < sizeof(*provider)) {
        write_error(error, error_capacity,
                    "SYCL provider does not support requested performance ABI");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *provider = keysearcher_gpu_performance_provider_v1{
        sizeof(*provider), KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1,
        enumerate_performance_variant, create_performance_variant_device,
    };
    return KEYSEARCHER_GPU_STATUS_OK;
}
