/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Complete mock GPU provider used to exercise the dynamic loader. It has no
 * vendor dependency and intentionally exposes observable device, benchmark and
 * search behavior so loader tests cover more than symbol lookup.
 */
#include <keysearcher/gpu_provider.h>

#include <algorithm>
#include <cstring>
#include <string_view>

extern "C" int keysearcher_mock_runtime_marker();

namespace {

bool copy_string(char* destination, size_t capacity, std::string_view value)
{
    if (destination == nullptr || value.size() >= capacity) {
        return false;
    }
    std::copy(value.begin(), value.end(), destination);
    destination[value.size()] = '\0';
    return true;
}

struct MockDevice {
    uint32_t index;
};

keysearcher_gpu_status enumerate_device(
    uint32_t ordinal, keysearcher_gpu_device_info_v1* device, char*, size_t)
{
    if (ordinal != 0U) {
        return KEYSEARCHER_GPU_STATUS_END;
    }
    if (device == nullptr || device->struct_size < sizeof(*device)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    device->provider_device_index = 9U;
    device->compute_major = 3U;
    device->compute_minor = 4U;
    if (!copy_string(device->stable_id, sizeof(device->stable_id),
                     "dynamic-mock-9") ||
        !copy_string(device->display_name, sizeof(device->display_name),
                     "Dynamic Mock GPU")) {
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status create_device(
    uint32_t index, void** handle, char*, size_t)
{
    if (index != 9U || handle == nullptr) {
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
    void* handle, char* output, size_t capacity, char*, size_t)
{
    if (handle == nullptr ||
        !copy_string(output, capacity, "dynamic-mock-v1")) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status benchmark(
    void* handle, uint64_t* rate, char*, size_t)
{
    if (handle == nullptr || rate == nullptr) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *rate = UINT64_C(987654);
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status search(
    void* handle, const keysearcher_gpu_search_request_v1* request,
    const keysearcher_gpu_callbacks_v2* callbacks,
    keysearcher_gpu_search_result_v1* result, char*, size_t)
{
    if (handle == nullptr || request == nullptr || callbacks == nullptr ||
        result == nullptr || callbacks->candidate == nullptr ||
        request->struct_size < sizeof(*request) ||
        callbacks->struct_size < sizeof(*callbacks) ||
        result->struct_size < sizeof(*result)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    const uint8_t candidate[7]{};
    if (callbacks->candidate(callbacks->context, candidate) !=
        KEYSEARCHER_GPU_STATUS_OK) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    if (callbacks->progress != nullptr &&
        callbacks->progress(callbacks->context,
                            request->end_group - request->first_group) !=
            KEYSEARCHER_GPU_STATUS_OK) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    result->candidates_tested = 2U;
    result->candidates_found = 1U;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status telemetry(
    void*, keysearcher_gpu_telemetry_v2* sample, char*, size_t)
{
    if (sample == nullptr || sample->struct_size < sizeof(*sample)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    sample->available_fields = 0U;
    return KEYSEARCHER_GPU_STATUS_END;
}

}  // namespace

extern "C" keysearcher_gpu_status keysearcher_gpu_provider_query(
    uint32_t requested_abi, keysearcher_gpu_provider_v2* provider,
    size_t table_size, char*, size_t)
{
    if (requested_abi != KEYSEARCHER_GPU_PROVIDER_ABI_V2 || provider == nullptr ||
        table_size < sizeof(*provider) ||
        keysearcher_mock_runtime_marker() != 0x4B53) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    keysearcher_gpu_provider_v2 table{};
    table.struct_size = sizeof(table);
    table.abi_version = KEYSEARCHER_GPU_PROVIDER_ABI_V2;
    table.provider_name = "dynamic-mock";
    table.provider_version = "dynamic-mock-v1";
    table.enumerate_device = enumerate_device;
    table.create_device = create_device;
    table.destroy_device = destroy_device;
    table.configuration_fingerprint = configuration_fingerprint;
    table.benchmark = benchmark;
    table.search = search;
    table.telemetry = telemetry;
    *provider = table;
    return KEYSEARCHER_GPU_STATUS_OK;
}
