/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Built-in Metal implementation of the search and optional performance ABI
 * v2 contracts. It contains callback and exception translation; Objective-C
 * and Metal objects remain owned by the engine behind the opaque device
 * handle. Performance variants are offline-only and never enter campaign
 * selection.
 */
#include "engine.hpp"

#include <keysearcher/metal_backend.hpp>

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>
#include <string_view>

namespace {

bool copy_output(char* destination, std::size_t capacity, std::string_view value)
{
    if (destination == nullptr || capacity == 0U || value.size() >= capacity) {
        return false;
    }
    std::memcpy(destination, value.data(), value.size());
    destination[value.size()] = '\0';
    return true;
}

void write_error(char* destination, std::size_t capacity, std::string_view value)
{
    if (destination == nullptr || capacity == 0U) {
        return;
    }
    const std::size_t count = std::min(capacity - 1U, value.size());
    std::memcpy(destination, value.data(), count);
    destination[count] = '\0';
}

keysearcher_gpu_status enumerate_device(
    std::uint32_t ordinal, keysearcher_gpu_device_info_v1* output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity, "invalid Metal device output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const auto discovery = keysearcher::metal_backend::discover_devices();
        if (ordinal >= discovery.devices.size()) {
            return KEYSEARCHER_GPU_STATUS_END;
        }
        const auto& device = discovery.devices[ordinal];
        if (!copy_output(output->stable_id, sizeof(output->stable_id),
                         device.stable_id) ||
            !copy_output(output->display_name, sizeof(output->display_name),
                         device.display_name)) {
            write_error(error, error_capacity,
                        "Metal device identity exceeds ABI capacity");
            return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
        }
        output->provider_device_index = device.provider_index;
        output->compute_major = device.apple_family;
        output->compute_minor = 0U;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status create_device(
    std::uint32_t device_index, void** output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr) {
        write_error(error, error_capacity, "Metal device handle output is null");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *output = nullptr;
    try {
        *output = new keysearcher::metal_backend::MetalEngine(device_index);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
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
                    "invalid Metal performance-variant output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const auto discovery = keysearcher::metal_backend::discover_devices();
        if (device_index >= discovery.devices.size()) {
            throw std::out_of_range("Metal provider device index is invalid");
        }
        if (ordinal >= keysearcher::metal_backend::kPerformanceVariants.size()) {
            return KEYSEARCHER_GPU_STATUS_END;
        }
        const auto& variant =
            keysearcher::metal_backend::kPerformanceVariants[ordinal];
        if (!copy_output(output->id, sizeof(output->id), variant.id) ||
            !copy_output(output->display_name, sizeof(output->display_name),
                         variant.display_name)) {
            throw std::runtime_error(
                "Metal performance-variant identity exceeds ABI capacity");
        }
        output->flags = variant.production
            ? KEYSEARCHER_GPU_PERFORMANCE_VARIANT_PRODUCTION : 0U;
        output->work_group_size = variant.thread_group_size;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::out_of_range& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status create_performance_variant_device(
    std::uint32_t device_index, const char* variant_id, void** output,
    char* error, std::size_t error_capacity)
{
    if (variant_id == nullptr || output == nullptr) {
        write_error(error, error_capacity,
                    "invalid Metal performance-variant device request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *output = nullptr;
    try {
        const auto variant =
            keysearcher::metal_backend::find_performance_variant(variant_id);
        if (!variant) {
            throw std::invalid_argument(
                "unknown Metal performance-variant ID");
        }
        *output = new keysearcher::metal_backend::MetalEngine(
            device_index, *variant);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::invalid_argument& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::out_of_range& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status describe_performance_variant(
    std::uint32_t device_index, const char* variant_id,
    keysearcher_gpu_performance_resources_v2* output,
    char* error, std::size_t error_capacity)
{
    if (variant_id == nullptr || output == nullptr ||
        output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity,
                    "invalid Metal performance-resource request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const auto variant =
            keysearcher::metal_backend::find_performance_variant(variant_id);
        if (!variant) {
            throw std::invalid_argument(
                "unknown Metal performance-variant ID");
        }
        const auto discovery = keysearcher::metal_backend::discover_devices();
        if (device_index >= discovery.devices.size()) {
            throw std::out_of_range("Metal provider device index is invalid");
        }
        const std::string architecture = "apple" + std::to_string(
            discovery.devices[device_index].apple_family);
        if (!copy_output(output->architecture, sizeof(output->architecture),
                         architecture)) {
            throw std::runtime_error(
                "Metal architecture exceeds performance ABI capacity");
        }
        /* Pipeline construction belongs to variant creation, where an
         * unsupported experiment is isolated without suppressing production
         * evidence. Metal does not expose register/private-memory counts, so
         * discovery reports only stable device and workload facts here. */
        output->available_fields =
            KEYSEARCHER_GPU_RESOURCE_ARCHITECTURE |
            KEYSEARCHER_GPU_RESOURCE_DYNAMIC_SHARED_MEMORY |
            KEYSEARCHER_GPU_RESOURCE_BENCHMARK_WORKLOAD;
        output->dynamic_shared_memory_bytes_per_work_group =
            keysearcher::metal_backend::dynamic_threadgroup_memory_bytes(
                variant->threadgroup_storage);
        output->benchmark_candidates =
            keysearcher::metal_backend::kPerformanceBenchmarkCandidates;
        output->benchmark_work_records =
            keysearcher::metal_backend::kPerformanceBenchmarkWorkRecords;
        output->benchmark_launches = static_cast<std::uint32_t>(
            (keysearcher::metal_backend::kPerformanceBenchmarkWorkRecords +
             variant->work_capacity - 1U) / variant->work_capacity);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::invalid_argument& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::out_of_range& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status benchmark_performance_variant(
    void* handle, keysearcher_gpu_performance_sample_v2* output,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || output == nullptr ||
        output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity,
                    "invalid Metal detailed benchmark output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const auto sample =
            static_cast<keysearcher::metal_backend::MetalEngine*>(handle)
                ->capture_performance_sample();
        output->available_fields =
            KEYSEARCHER_GPU_PERFORMANCE_SAMPLE_DEVICE_TIME;
        output->candidates_tested = sample.candidates_tested;
        output->wall_time_nanoseconds = sample.wall_time_nanoseconds;
        output->device_time_nanoseconds = sample.device_time_nanoseconds;
        output->launch_count = sample.launch_count;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

void destroy_device(void* handle)
{
    delete static_cast<keysearcher::metal_backend::MetalEngine*>(handle);
}

keysearcher_gpu_status configuration_fingerprint(
    void* handle, char* output, std::size_t output_capacity,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr ||
        !copy_output(output, output_capacity,
            static_cast<keysearcher::metal_backend::MetalEngine*>(handle)
                ->configuration_fingerprint())) {
        write_error(error, error_capacity, "invalid Metal fingerprint output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status benchmark_device(
    void* handle, std::uint64_t* rate,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || rate == nullptr) {
        write_error(error, error_capacity, "invalid Metal benchmark output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        *rate = static_cast<keysearcher::metal_backend::MetalEngine*>(handle)
                    ->benchmark();
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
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
        write_error(error, error_capacity, "invalid Metal search request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        keysearcher::cmd05::Output target{};
        std::copy_n(request->target, target.size(), target.begin());
        const auto candidate = [callbacks](const keysearcher::cmd05::Key& key) {
            return callbacks->candidate(callbacks->context, key.data()) ==
                   KEYSEARCHER_GPU_STATUS_OK;
        };
        const keysearcher::metal_backend::ProgressCallback progress =
            callbacks->progress == nullptr
                ? keysearcher::metal_backend::ProgressCallback{}
                : [callbacks](std::uint64_t groups) {
                    return callbacks->progress(callbacks->context, groups) ==
                           KEYSEARCHER_GPU_STATUS_OK;
                };
        const keysearcher::metal_backend::BatchCallback batch =
            callbacks->batch_complete == nullptr
                ? keysearcher::metal_backend::BatchCallback{}
                : [callbacks]() {
                    return callbacks->batch_complete(callbacks->context) ==
                           KEYSEARCHER_GPU_STATUS_OK;
                };
        const auto backend_result =
            static_cast<keysearcher::metal_backend::MetalEngine*>(handle)->search(
                request->first_group, request->end_group, target,
                candidate, progress, batch);
        result->candidates_tested = backend_result.candidates_tested;
        result->candidates_found = backend_result.candidates_found;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const keysearcher::metal_backend::CallbackFailure& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status telemetry_device(
    void*, keysearcher_gpu_telemetry_v2* telemetry,
    char* error, std::size_t error_capacity)
{
    if (telemetry == nullptr || telemetry->struct_size < sizeof(*telemetry)) {
        write_error(error, error_capacity, "invalid Metal telemetry output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    telemetry->available_fields = 0U;
    return KEYSEARCHER_GPU_STATUS_END;
}

}  // namespace

namespace keysearcher {

keysearcher_gpu_provider_v2 builtin_metal_provider()
{
    return keysearcher_gpu_provider_v2{
        sizeof(keysearcher_gpu_provider_v2), KEYSEARCHER_GPU_PROVIDER_ABI_V2,
        metal_backend::kProviderName.data(),
        metal_backend::kProviderVersion.data(),
        enumerate_device, create_device, destroy_device,
        configuration_fingerprint, benchmark_device, search_device,
        telemetry_device};
}

keysearcher_gpu_performance_provider_v2 builtin_metal_performance_provider()
{
    return keysearcher_gpu_performance_provider_v2{
        sizeof(keysearcher_gpu_performance_provider_v2),
        KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2,
        enumerate_performance_variant, create_performance_variant_device,
        describe_performance_variant, benchmark_performance_variant};
}

}  // namespace keysearcher
