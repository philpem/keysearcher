/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side conformance test for the versioned GPU provider ABI. A mock
 * provider exercises enumeration, handle ownership, callbacks and bounded
 * result storage without relying on a vendor runtime.
 */
#include <keysearcher/gpu_provider.h>

#include <cstdlib>
#include <cstring>
#include <iostream>

namespace {

struct MockDevice {
    uint32_t index;
};

struct CallbackEvidence {
    unsigned candidates;
    uint64_t completed_groups;
};

keysearcher_gpu_status enumerate_device(
    uint32_t ordinal, keysearcher_gpu_device_info_v1* device, char*, size_t)
{
    if (ordinal != 0U) {
        return KEYSEARCHER_GPU_STATUS_END;
    }
    if (device == nullptr ||
        device->struct_size != sizeof(keysearcher_gpu_device_info_v1)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    device->provider_device_index = 7U;
    std::strcpy(device->stable_id, "mock-device-7");
    std::strcpy(device->display_name, "Mock GPU");
    device->compute_major = 1U;
    device->compute_minor = 2U;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status create_device(
    uint32_t index, void** handle, char*, size_t)
{
    if (handle == nullptr || index != 7U) {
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
    void* handle, char* fingerprint, size_t capacity, char*, size_t)
{
    if (handle == nullptr || fingerprint == nullptr || capacity < 8U) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    std::strcpy(fingerprint, "mock-v1");
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status benchmark(
    void* handle, uint64_t* rate, char*, size_t)
{
    if (handle == nullptr || rate == nullptr) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *rate = UINT64_C(123456);
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status search(
    void* handle, const keysearcher_gpu_search_request_v1* request,
    const keysearcher_gpu_callbacks_v1* callbacks,
    keysearcher_gpu_search_result_v1* result, char*, size_t)
{
    if (handle == nullptr || request == nullptr || callbacks == nullptr ||
        result == nullptr || request->struct_size != sizeof(*request) ||
        callbacks->struct_size != sizeof(*callbacks) ||
        result->struct_size != sizeof(*result)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    const uint8_t candidate[7] = {0U, 1U, 2U, 3U, 4U, 5U, 6U};
    if (callbacks->candidate(callbacks->context, candidate) !=
            KEYSEARCHER_GPU_STATUS_OK ||
        callbacks->progress(callbacks->context, 2U) !=
            KEYSEARCHER_GPU_STATUS_OK) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    result->candidates_tested = 512U;
    result->candidates_found = 1U;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status candidate_callback(void* context, const uint8_t candidate[7])
{
    auto& evidence = *static_cast<CallbackEvidence*>(context);
    if (candidate[0] != 0U || candidate[6] != 6U) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    ++evidence.candidates;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status progress_callback(void* context, uint64_t groups)
{
    auto& evidence = *static_cast<CallbackEvidence*>(context);
    evidence.completed_groups = groups;
    return KEYSEARCHER_GPU_STATUS_OK;
}

}  // namespace

extern "C" keysearcher_gpu_status keysearcher_gpu_provider_query(
    uint32_t requested_abi, keysearcher_gpu_provider_v1* provider,
    size_t table_size, char*, size_t)
{
    if (requested_abi != KEYSEARCHER_GPU_PROVIDER_ABI_V1 || provider == nullptr ||
        table_size < sizeof(*provider)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *provider = keysearcher_gpu_provider_v1{
        sizeof(*provider), KEYSEARCHER_GPU_PROVIDER_ABI_V1, "mock", "mock/1",
        enumerate_device, create_device, destroy_device,
        configuration_fingerprint, benchmark, search};
    return KEYSEARCHER_GPU_STATUS_OK;
}

int main()
{
    char error[128]{};
    keysearcher_gpu_provider_v1 provider{};
    if (keysearcher_gpu_provider_query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V1, &provider, sizeof(provider),
            error, sizeof(error)) != KEYSEARCHER_GPU_STATUS_OK ||
        provider.abi_version != KEYSEARCHER_GPU_PROVIDER_ABI_V1) {
        std::cerr << "mock provider did not negotiate ABI v1\n";
        return EXIT_FAILURE;
    }
    keysearcher_gpu_provider_v1 unsupported{};
    if (keysearcher_gpu_provider_query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V1 + 1U, &unsupported,
            sizeof(unsupported), error, sizeof(error)) !=
        KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT) {
        std::cerr << "mock provider accepted an unsupported ABI version\n";
        return EXIT_FAILURE;
    }
    keysearcher_gpu_device_info_v1 info{};
    info.struct_size = sizeof(info);
    if (provider.enumerate_device(0U, &info, error, sizeof(error)) !=
            KEYSEARCHER_GPU_STATUS_OK ||
        std::strcmp(info.stable_id, "mock-device-7") != 0) {
        std::cerr << "provider enumeration did not return the mock device\n";
        return EXIT_FAILURE;
    }
    keysearcher_gpu_device_info_v1 end_info{};
    end_info.struct_size = sizeof(end_info);
    if (provider.enumerate_device(1U, &end_info, error, sizeof(error)) !=
        KEYSEARCHER_GPU_STATUS_END) {
        std::cerr << "provider enumeration did not terminate explicitly\n";
        return EXIT_FAILURE;
    }
    void* handle = nullptr;
    if (provider.create_device(info.provider_device_index, &handle, error,
                               sizeof(error)) != KEYSEARCHER_GPU_STATUS_OK) {
        std::cerr << "provider did not create the selected device\n";
        return EXIT_FAILURE;
    }
    uint64_t rate = 0U;
    char fingerprint[KEYSEARCHER_GPU_VERSION_CAPACITY]{};
    CallbackEvidence evidence{};
    keysearcher_gpu_search_request_v1 request{};
    request.struct_size = sizeof(request);
    request.end_group = 2U;
    keysearcher_gpu_callbacks_v1 callbacks{
        sizeof(callbacks), &evidence, candidate_callback, progress_callback};
    keysearcher_gpu_search_result_v1 result{};
    result.struct_size = sizeof(result);
    const keysearcher_gpu_status benchmark_status =
        provider.benchmark(handle, &rate, error, sizeof(error));
    const keysearcher_gpu_status fingerprint_status =
        provider.configuration_fingerprint(
            handle, fingerprint, sizeof(fingerprint), error, sizeof(error));
    const keysearcher_gpu_status search_status = provider.search(
        handle, &request, &callbacks, &result, error, sizeof(error));
    provider.destroy_device(handle);
    if (benchmark_status != KEYSEARCHER_GPU_STATUS_OK || rate != 123456U ||
        fingerprint_status != KEYSEARCHER_GPU_STATUS_OK ||
        std::strcmp(fingerprint, "mock-v1") != 0 ||
        search_status != KEYSEARCHER_GPU_STATUS_OK ||
        result.candidates_tested != 512U || result.candidates_found != 1U ||
        evidence.candidates != 1U || evidence.completed_groups != 2U) {
        std::cerr << "provider operations did not preserve ABI data and callbacks\n";
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher GPU-provider ABI tests passed\n";
    return EXIT_SUCCESS;
}
