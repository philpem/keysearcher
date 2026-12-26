/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA implementation of GPU-provider ABI v2. Vendor objects and C++
 * exceptions remain on this side of the boundary; the opaque handle owns the
 * existing CUDA SearchBackend implementation.
 */
#include <keysearcher/gpu_provider.h>

#include "native_backend.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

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

class CallbackFailure final : public std::runtime_error {
public:
    CallbackFailure() : std::runtime_error("worker callback failed") {}
};

class CandidateForwarder {
public:
    explicit CandidateForwarder(const keysearcher_gpu_callbacks_v2& callbacks)
        : callbacks_(callbacks)
    {
    }

    void operator()(const keysearcher::cmd05::Key& candidate) const
    {
        if (callbacks_.candidate(callbacks_.context, candidate.data()) !=
            KEYSEARCHER_GPU_STATUS_OK) {
            throw CallbackFailure();
        }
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

    void operator()(std::uint64_t groups_completed) const
    {
        if (callbacks_.progress(callbacks_.context, groups_completed) !=
            KEYSEARCHER_GPU_STATUS_OK) {
            throw CallbackFailure();
        }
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

    void operator()() const
    {
        if (callbacks_.batch_complete(callbacks_.context) !=
            KEYSEARCHER_GPU_STATUS_OK) {
            throw CallbackFailure();
        }
    }

private:
    const keysearcher_gpu_callbacks_v2& callbacks_;
};

keysearcher_gpu_status enumerate_device(
    uint32_t ordinal, keysearcher_gpu_device_info_v1* output,
    char* error, size_t error_capacity)
{
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity, "invalid CUDA device output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const keysearcher::CudaDiscoveryResult discovery =
            keysearcher::discover_cuda_devices_native();
        if (ordinal >= discovery.devices.size()) {
            if (!discovery.warnings.empty()) {
                write_error(error, error_capacity, discovery.warnings.front());
                return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
            }
            return KEYSEARCHER_GPU_STATUS_END;
        }
        const keysearcher::CudaDeviceInfo& device = discovery.devices[ordinal];
        if (!copy_output(output->stable_id, sizeof(output->stable_id),
                         device.stable_id) ||
            !copy_output(output->display_name, sizeof(output->display_name),
                         device.display_name)) {
            write_error(error, error_capacity,
                        "CUDA device identity exceeds ABI capacity");
            return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
        }
        output->provider_device_index = device.device_index;
        output->compute_major = static_cast<uint32_t>(device.compute_major);
        output->compute_minor = static_cast<uint32_t>(device.compute_minor);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status create_device(
    uint32_t device_index, void** output, char* error, size_t error_capacity)
{
    if (output == nullptr) {
        write_error(error, error_capacity, "CUDA device handle output is null");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *output = nullptr;
    try {
        *output = keysearcher::make_cuda_backend_native(device_index).release();
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

void destroy_device(void* handle)
{
    delete static_cast<keysearcher::SearchBackend*>(handle);
}

keysearcher_gpu_status configuration_fingerprint(
    void* handle, char* output, size_t output_capacity,
    char* error, size_t error_capacity)
{
    if (handle == nullptr ||
        !copy_output(output, output_capacity,
                     static_cast<keysearcher::SearchBackend*>(handle)
                         ->configuration_fingerprint())) {
        write_error(error, error_capacity, "invalid CUDA fingerprint output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status benchmark_device(
    void* handle, uint64_t* rate, char* error, size_t error_capacity)
{
    if (handle == nullptr || rate == nullptr) {
        write_error(error, error_capacity, "invalid CUDA benchmark output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        *rate = static_cast<keysearcher::SearchBackend*>(handle)->benchmark();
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
    char* error, size_t error_capacity)
{
    if (handle == nullptr || request == nullptr || callbacks == nullptr ||
        result == nullptr || request->struct_size < sizeof(*request) ||
        callbacks->struct_size < sizeof(*callbacks) ||
        result->struct_size < sizeof(*result) || callbacks->candidate == nullptr) {
        write_error(error, error_capacity, "invalid CUDA search request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        keysearcher::cmd05::Output target{};
        std::copy_n(request->target, target.size(), target.begin());
        const keysearcher::CandidateCallback candidate =
            CandidateForwarder(*callbacks);
        const keysearcher::ProgressCallback progress = callbacks->progress == nullptr
            ? keysearcher::ProgressCallback{}
            : keysearcher::ProgressCallback(ProgressForwarder(*callbacks));
        const keysearcher::BatchCallback batch =
            callbacks->batch_complete == nullptr
            ? keysearcher::BatchCallback{}
            : keysearcher::BatchCallback(BatchForwarder(*callbacks));
        const keysearcher::SearchResult backend_result =
            static_cast<keysearcher::SearchBackend*>(handle)->search(
                request->first_group, request->end_group, target, candidate,
                progress, batch);
        result->candidates_tested = backend_result.candidates_tested;
        result->candidates_found = backend_result.candidates_found;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const CallbackFailure& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status telemetry_device(
    void* handle, keysearcher_gpu_telemetry_v2* telemetry,
    char* error, size_t error_capacity)
{
    if (handle == nullptr || telemetry == nullptr ||
        telemetry->struct_size < sizeof(*telemetry)) {
        write_error(error, error_capacity, "invalid CUDA telemetry output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        telemetry->available_fields = 0U;
        const std::optional<keysearcher::GpuTelemetry> sample =
            static_cast<keysearcher::SearchBackend*>(handle)->gpu_telemetry();
        if (!sample) {
            return KEYSEARCHER_GPU_STATUS_END;
        }
        if (sample->temperature_celsius) {
            telemetry->temperature_millidegrees_celsius =
                static_cast<std::int32_t>(*sample->temperature_celsius * 1000.0);
            telemetry->available_fields |=
                KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE;
        }
        if (sample->power_watts) {
            telemetry->power_milliwatts =
                static_cast<std::uint64_t>(*sample->power_watts * 1000.0);
            telemetry->available_fields |= KEYSEARCHER_GPU_TELEMETRY_POWER;
        }
        if (sample->utilization_percent) {
            telemetry->utilization_permille =
                static_cast<std::uint32_t>(*sample->utilization_percent * 10.0);
            telemetry->available_fields |=
                KEYSEARCHER_GPU_TELEMETRY_UTILIZATION;
        }
        return telemetry->available_fields == 0U
            ? KEYSEARCHER_GPU_STATUS_END
            : KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

}  // namespace

extern "C" keysearcher_gpu_status keysearcher_gpu_provider_query(
    uint32_t requested_abi, keysearcher_gpu_provider_v2* provider,
    size_t table_size, char* error, size_t error_capacity)
{
    if (requested_abi != KEYSEARCHER_GPU_PROVIDER_ABI_V2 || provider == nullptr ||
        table_size < sizeof(*provider)) {
        write_error(error, error_capacity,
                    "CUDA provider does not support requested ABI");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *provider = keysearcher_gpu_provider_v2{
        sizeof(*provider), KEYSEARCHER_GPU_PROVIDER_ABI_V2,
        "cuda", "cuda-word-bitsliced-v2", enumerate_device, create_device,
        destroy_device, configuration_fingerprint, benchmark_device, search_device,
        telemetry_device};
    return KEYSEARCHER_GPU_STATUS_OK;
}
