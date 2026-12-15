/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Configurable provider shared object for registry tests. CMake builds this
 * source as cuda, hip and sycl providers with distinct stable identities. Each
 * instance implements the immutable local self-test vectors without requiring
 * a vendor runtime.
 */
#include <keysearcher/gpu_provider.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>

#ifndef KEYSEARCHER_TEST_PROVIDER_NAME
#error "registry mock requires KEYSEARCHER_TEST_PROVIDER_NAME"
#endif
#ifndef KEYSEARCHER_TEST_PROVIDER_STABLE_ID
#error "registry mock requires KEYSEARCHER_TEST_PROVIDER_STABLE_ID"
#endif

namespace {

constexpr std::string_view kProviderName = KEYSEARCHER_TEST_PROVIDER_NAME;
constexpr std::string_view kStableId = KEYSEARCHER_TEST_PROVIDER_STABLE_ID;
constexpr std::array<std::uint8_t, 8> kDiagnosticTarget = {
    0xEEU, 0xF6U, 0xB0U, 0x57U, 0xF9U, 0x2CU, 0x76U, 0x92U,
};

struct MockDevice {
    std::uint32_t index;
};

bool copy_string(char* destination, std::size_t capacity,
                 std::string_view value)
{
    if (destination == nullptr || value.size() >= capacity) {
        return false;
    }
    std::copy(value.begin(), value.end(), destination);
    destination[value.size()] = '\0';
    return true;
}

keysearcher_gpu_status enumerate_device(
    std::uint32_t ordinal, keysearcher_gpu_device_info_v1* device,
    char*, std::size_t)
{
    if (ordinal != 0U) {
        return KEYSEARCHER_GPU_STATUS_END;
    }
    if (device == nullptr || device->struct_size < sizeof(*device)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    device->provider_device_index = 7U;
    device->compute_major = 1U;
    device->compute_minor = 0U;
    const std::string display_name = std::string(kProviderName) + " test GPU";
    if (!copy_string(device->stable_id, sizeof(device->stable_id), kStableId) ||
        !copy_string(device->display_name, sizeof(device->display_name),
                     display_name)) {
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status create_device(
    std::uint32_t index, void** handle, char*, std::size_t)
{
    if (index != 7U || handle == nullptr) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *handle = new MockDevice{index};
    return KEYSEARCHER_GPU_STATUS_OK;
}

void destroy_device(void* handle)
{
    delete static_cast<MockDevice*>(handle);
}

keysearcher_gpu_status configuration_fingerprint(
    void* handle, char* output, std::size_t capacity, char*, std::size_t)
{
    const std::string fingerprint = std::string(kProviderName) + "-mock-v1";
    if (handle == nullptr || !copy_string(output, capacity, fingerprint)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status benchmark_device(
    void* handle, std::uint64_t* rate, char*, std::size_t)
{
    if (handle == nullptr || rate == nullptr) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *rate = 1000000U;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status search_device(
    void* handle, const keysearcher_gpu_search_request_v1* request,
    const keysearcher_gpu_callbacks_v2* callbacks,
    keysearcher_gpu_search_result_v1* result, char*, std::size_t)
{
    if (handle == nullptr || request == nullptr || callbacks == nullptr ||
        result == nullptr || callbacks->candidate == nullptr ||
        request->struct_size < sizeof(*request) ||
        callbacks->struct_size < sizeof(*callbacks) ||
        result->struct_size < sizeof(*result) ||
        request->end_group < request->first_group) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    const bool diagnostic_target = std::equal(
        kDiagnosticTarget.begin(), kDiagnosticTarget.end(), request->target);
    std::uint64_t found = 0U;
    if (diagnostic_target && request->first_group == 0U &&
        request->end_group == 1U) {
        const std::uint8_t zero_key[7]{};
        if (callbacks->candidate(callbacks->context, zero_key) !=
            KEYSEARCHER_GPU_STATUS_OK) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        found = 1U;
    }
    if (callbacks->progress != nullptr &&
        callbacks->progress(callbacks->context,
                            request->end_group - request->first_group) !=
            KEYSEARCHER_GPU_STATUS_OK) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    result->candidates_tested = request->end_group - request->first_group;
    result->candidates_found = found;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status telemetry_device(
    void*, keysearcher_gpu_telemetry_v2* telemetry, char*, std::size_t)
{
    if (telemetry == nullptr || telemetry->struct_size < sizeof(*telemetry)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    telemetry->available_fields = 0U;
    return KEYSEARCHER_GPU_STATUS_END;
}

}  // namespace

extern "C" keysearcher_gpu_status keysearcher_gpu_provider_query(
    std::uint32_t requested_abi, keysearcher_gpu_provider_v2* provider,
    std::size_t table_size, char*, std::size_t)
{
    if (requested_abi != KEYSEARCHER_GPU_PROVIDER_ABI_V2 || provider == nullptr ||
        table_size < sizeof(*provider)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *provider = keysearcher_gpu_provider_v2{
        sizeof(*provider), KEYSEARCHER_GPU_PROVIDER_ABI_V2,
        KEYSEARCHER_TEST_PROVIDER_NAME,
        KEYSEARCHER_TEST_PROVIDER_NAME "-mock-v1",
        enumerate_device, create_device, destroy_device,
        configuration_fingerprint, benchmark_device, search_device,
        telemetry_device,
    };
    return KEYSEARCHER_GPU_STATUS_OK;
}
