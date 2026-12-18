/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Complete mock GPU provider used to exercise the dynamic loader. It has no
 * vendor dependency and intentionally exposes observable device, benchmark and
 * search behavior so loader tests cover more than symbol lookup.
 */
#include <keysearcher/gpu_performance_provider.h>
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
    bool experimental;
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
    *handle = new MockDevice{index, false};
    return KEYSEARCHER_GPU_STATUS_OK;
}

void destroy_device(void* handle)
{
    delete static_cast<MockDevice*>(handle);
}

keysearcher_gpu_status configuration_fingerprint(
    void* handle, char* output, size_t capacity, char*, size_t)
{
    if (handle == nullptr) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    const auto* device = static_cast<const MockDevice*>(handle);
    const std::string_view fingerprint = device->experimental
        ? "dynamic-mock-v1-experimental" : "dynamic-mock-v1";
    if (!copy_string(output, capacity, fingerprint)) {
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
    const auto* device = static_cast<const MockDevice*>(handle);
    *rate = device->experimental ? UINT64_C(1234567) : UINT64_C(987654);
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

keysearcher_gpu_status enumerate_performance_variant(
    uint32_t index, uint32_t ordinal,
    keysearcher_gpu_performance_variant_v1* variant, char*, size_t)
{
    if (index != 9U || variant == nullptr ||
        variant->struct_size < sizeof(*variant)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    if (ordinal > 1U) {
        return KEYSEARCHER_GPU_STATUS_END;
    }
    const bool production = ordinal == 0U;
    variant->flags = production
        ? KEYSEARCHER_GPU_PERFORMANCE_VARIANT_PRODUCTION : 0U;
    variant->work_group_size = production ? 128U : 64U;
    if (!copy_string(variant->id, sizeof(variant->id),
                     production ? "production" : "experimental") ||
        !copy_string(variant->display_name, sizeof(variant->display_name),
                     production ? "Production" : "Experimental")) {
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status create_performance_variant(
    uint32_t index, const char* variant_id, void** handle, char*, size_t)
{
    if (index != 9U || variant_id == nullptr || handle == nullptr) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    const std::string_view id(variant_id);
    if (id != "production" && id != "experimental") {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *handle = new MockDevice{index, id == "experimental"};
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status describe_performance_variant(
    uint32_t index, const char* variant_id,
    keysearcher_gpu_performance_resources_v2* resources, char*, size_t)
{
    if (index != 9U || variant_id == nullptr || resources == nullptr ||
        resources->struct_size < sizeof(*resources)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    const std::string_view id(variant_id);
    if (id != "production" && id != "experimental") {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    resources->available_fields =
        KEYSEARCHER_GPU_RESOURCE_ARCHITECTURE |
        KEYSEARCHER_GPU_RESOURCE_REGISTERS |
        KEYSEARCHER_GPU_RESOURCE_PRIVATE_MEMORY |
        KEYSEARCHER_GPU_RESOURCE_BENCHMARK_WORKLOAD;
    if (!copy_string(resources->architecture,
                     sizeof(resources->architecture), "mock-architecture")) {
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
    resources->registers_per_work_item = id == "production" ? 32U : 48U;
    resources->private_memory_bytes_per_work_item = 16U;
    resources->benchmark_candidates = 1234567U;
    resources->benchmark_work_records = 2U;
    resources->benchmark_launches = 4U;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status benchmark_performance_variant(
    void* handle, keysearcher_gpu_performance_sample_v2* sample, char*, size_t)
{
    if (handle == nullptr || sample == nullptr ||
        sample->struct_size < sizeof(*sample)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    sample->available_fields =
        KEYSEARCHER_GPU_PERFORMANCE_SAMPLE_DEVICE_TIME;
    sample->candidates_tested = 1234567U;
    sample->wall_time_nanoseconds = UINT64_C(1000000000);
    sample->device_time_nanoseconds = UINT64_C(750000000);
    sample->launch_count = 4U;
    return KEYSEARCHER_GPU_STATUS_OK;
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

extern "C" keysearcher_gpu_status keysearcher_gpu_performance_provider_query(
    uint32_t requested_abi, void* provider,
    size_t table_size, char*, size_t)
{
    if (provider == nullptr) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    if (requested_abi == KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2 &&
        table_size >= sizeof(keysearcher_gpu_performance_provider_v2)) {
        *static_cast<keysearcher_gpu_performance_provider_v2*>(provider) =
            keysearcher_gpu_performance_provider_v2{
                sizeof(keysearcher_gpu_performance_provider_v2),
                KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2,
                enumerate_performance_variant,
                create_performance_variant,
                describe_performance_variant,
                benchmark_performance_variant,
            };
        return KEYSEARCHER_GPU_STATUS_OK;
    }
    if (requested_abi == KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 &&
        table_size >= sizeof(keysearcher_gpu_performance_provider_v1)) {
        *static_cast<keysearcher_gpu_performance_provider_v1*>(provider) =
            keysearcher_gpu_performance_provider_v1{
                sizeof(keysearcher_gpu_performance_provider_v1),
                KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1,
                enumerate_performance_variant,
                create_performance_variant,
            };
        return KEYSEARCHER_GPU_STATUS_OK;
    }
    return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
}
