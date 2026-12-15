/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side conformance test for the versioned GPU provider ABI. A mock
 * provider exercises enumeration, handle ownership, callbacks and bounded
 * result storage without relying on a vendor runtime.
 */
#include <keysearcher/gpu_provider.h>

#include "gpu_provider_adapter.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

bool copy_abi_string(char* destination, size_t capacity, std::string_view value)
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

struct CallbackEvidence {
    unsigned candidates;
    uint64_t completed_groups;
    unsigned completed_batches;
};

bool is_nonzero_byte(std::uint8_t byte)
{
    return byte != 0U;
}

struct CandidateCollector {
    unsigned* count;

    void operator()(const keysearcher::cmd05::Key& candidate) const
    {
        if (std::any_of(candidate.begin(), candidate.end(), is_nonzero_byte)) {
            throw std::runtime_error("adapter changed provider candidate bytes");
        }
        ++*count;
    }
};

struct ProgressCollector {
    uint64_t* groups;

    void operator()(uint64_t completed_groups) const
    {
        *groups = completed_groups;
    }
};

struct ThrowingCandidateCollector {
    void operator()(const keysearcher::cmd05::Key&) const
    {
        throw std::runtime_error("intentional callback failure");
    }
};

enum class SearchBehavior {
    valid,
    false_candidate,
    duplicate_candidate,
    wrong_candidate_count,
    wrong_match_count,
    excessive_progress,
    zero_progress,
    duplicate_progress,
    regressing_progress,
};

SearchBehavior search_behavior = SearchBehavior::valid;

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
    if (!copy_abi_string(device->stable_id, sizeof(device->stable_id),
                         "mock-device-7") ||
        !copy_abi_string(device->display_name, sizeof(device->display_name),
                         "Mock GPU")) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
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
    if (!copy_abi_string(fingerprint, capacity, "mock-v1")) {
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
    *rate = UINT64_C(123456);
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status search(
    void* handle, const keysearcher_gpu_search_request_v1* request,
    const keysearcher_gpu_callbacks_v2* callbacks,
    keysearcher_gpu_search_result_v1* result, char*, size_t)
{
    if (handle == nullptr || request == nullptr || callbacks == nullptr ||
        result == nullptr || request->struct_size != sizeof(*request) ||
        callbacks->struct_size != sizeof(*callbacks) ||
        result->struct_size != sizeof(*result)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    uint8_t candidate[7]{};
    if (search_behavior == SearchBehavior::false_candidate) {
        candidate[0] = 1U;
    }
    if (callbacks->candidate == nullptr ||
        callbacks->candidate(callbacks->context, candidate) !=
            KEYSEARCHER_GPU_STATUS_OK) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    if (search_behavior == SearchBehavior::duplicate_candidate &&
        callbacks->candidate(callbacks->context, candidate) !=
            KEYSEARCHER_GPU_STATUS_OK) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    if (callbacks->progress != nullptr) {
        std::uint64_t progress = request->end_group - request->first_group;
        if (search_behavior == SearchBehavior::excessive_progress) {
            ++progress;
        }
        if (search_behavior == SearchBehavior::zero_progress) {
            progress = 0U;
        }
        if (callbacks->progress(callbacks->context, progress) !=
            KEYSEARCHER_GPU_STATUS_OK) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        if (search_behavior == SearchBehavior::duplicate_progress &&
            callbacks->progress(callbacks->context, progress) !=
                KEYSEARCHER_GPU_STATUS_OK) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        if (search_behavior == SearchBehavior::regressing_progress &&
            callbacks->progress(callbacks->context, 0U) !=
                KEYSEARCHER_GPU_STATUS_OK) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
    }
    if (callbacks->batch_complete != nullptr &&
        callbacks->batch_complete(callbacks->context) !=
            KEYSEARCHER_GPU_STATUS_OK) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    result->candidates_tested = keysearcher::cmd05::candidate_count(
        request->first_group, request->end_group);
    if (search_behavior == SearchBehavior::wrong_candidate_count) {
        ++result->candidates_tested;
    }
    result->candidates_found =
        search_behavior == SearchBehavior::wrong_match_count ||
                search_behavior == SearchBehavior::duplicate_candidate
            ? 2U : 1U;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status candidate_callback(void* context, const uint8_t candidate[7])
{
    auto& evidence = *static_cast<CallbackEvidence*>(context);
    if (candidate[0] != 0U || candidate[6] != 0U) {
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
    ++evidence.candidates;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status telemetry(
    void*, keysearcher_gpu_telemetry_v2* sample, char*, size_t)
{
    if (sample == nullptr || sample->struct_size < sizeof(*sample)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    sample->available_fields = KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE;
    sample->temperature_millidegrees_celsius = 65000;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status progress_callback(void* context, uint64_t groups)
{
    auto& evidence = *static_cast<CallbackEvidence*>(context);
    evidence.completed_groups = groups;
    return KEYSEARCHER_GPU_STATUS_OK;
}

keysearcher_gpu_status batch_callback(void* context)
{
    auto& evidence = *static_cast<CallbackEvidence*>(context);
    ++evidence.completed_batches;
    return KEYSEARCHER_GPU_STATUS_OK;
}

}  // namespace

extern "C" keysearcher_gpu_status keysearcher_gpu_provider_query(
    uint32_t requested_abi, keysearcher_gpu_provider_v2* provider,
    size_t table_size, char*, size_t)
{
    if (requested_abi != KEYSEARCHER_GPU_PROVIDER_ABI_V2 || provider == nullptr ||
        table_size < sizeof(*provider)) {
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *provider = keysearcher_gpu_provider_v2{
        sizeof(*provider), KEYSEARCHER_GPU_PROVIDER_ABI_V2, "mock", "mock/1",
        enumerate_device, create_device, destroy_device,
        configuration_fingerprint, benchmark, search, telemetry};
    return KEYSEARCHER_GPU_STATUS_OK;
}

int main()
{
    keysearcher::cmd05::Key expected_key{};
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(expected_key);
    char error[128]{};
    keysearcher_gpu_provider_v2 provider{};
    if (keysearcher_gpu_provider_query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2, &provider, sizeof(provider),
            error, sizeof(error)) != KEYSEARCHER_GPU_STATUS_OK ||
        provider.abi_version != KEYSEARCHER_GPU_PROVIDER_ABI_V2) {
        std::cerr << "mock provider did not negotiate ABI v2\n";
        return EXIT_FAILURE;
    }
    keysearcher_gpu_provider_v2 unsupported{};
    if (keysearcher_gpu_provider_query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2 + 1U, &unsupported,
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
    std::copy(target.begin(), target.end(), request.target);
    keysearcher_gpu_callbacks_v2 callbacks{
        sizeof(callbacks), &evidence, candidate_callback, progress_callback,
        batch_callback};
    keysearcher_gpu_search_result_v1 result{};
    result.struct_size = sizeof(result);
    const keysearcher_gpu_status benchmark_status =
        provider.benchmark(handle, &rate, error, sizeof(error));
    const keysearcher_gpu_status fingerprint_status =
        provider.configuration_fingerprint(
            handle, fingerprint, sizeof(fingerprint), error, sizeof(error));
    const keysearcher_gpu_status search_status = provider.search(
        handle, &request, &callbacks, &result, error, sizeof(error));
    keysearcher_gpu_telemetry_v2 provider_telemetry{};
    provider_telemetry.struct_size = sizeof(provider_telemetry);
    const keysearcher_gpu_status telemetry_status = provider.telemetry(
        handle, &provider_telemetry, error, sizeof(error));
    provider.destroy_device(handle);
    if (benchmark_status != KEYSEARCHER_GPU_STATUS_OK || rate != 123456U ||
        fingerprint_status != KEYSEARCHER_GPU_STATUS_OK ||
        std::strcmp(fingerprint, "mock-v1") != 0 ||
        search_status != KEYSEARCHER_GPU_STATUS_OK ||
        telemetry_status != KEYSEARCHER_GPU_STATUS_OK ||
        provider_telemetry.available_fields !=
            KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE ||
        provider_telemetry.temperature_millidegrees_celsius != 65000 ||
        result.candidates_tested != 2U || result.candidates_found != 1U ||
        evidence.candidates != 1U || evidence.completed_groups != 2U ||
        evidence.completed_batches != 1U) {
        std::cerr << "provider operations did not preserve ABI data and callbacks\n";
        return EXIT_FAILURE;
    }
    const keysearcher::ProviderDiscoveryResult discovered =
        keysearcher::discover_provider_devices(provider);
    if (discovered.devices.size() != 1U ||
        discovered.devices.front().stable_id != "mock-device-7") {
        std::cerr << "host adapter did not preserve provider discovery evidence\n";
        return EXIT_FAILURE;
    }
    const std::unique_ptr<keysearcher::SearchBackend> backend =
        keysearcher::make_provider_backend(
            provider, discovered.devices.front().device_index);
    unsigned adapter_candidates = 0U;
    uint64_t adapter_groups = 0U;
    const keysearcher::SearchResult adapter_result = backend->search(
        0U, 2U, target, CandidateCollector{&adapter_candidates},
        ProgressCollector{&adapter_groups});
    const std::optional<keysearcher::GpuTelemetry> adapter_telemetry =
        backend->gpu_telemetry();
    if (backend->kind() != "mock" || backend->backend_version() != "mock/1" ||
        backend->configuration_fingerprint() != "mock-v1" ||
        backend->benchmark() != 123456U ||
        !adapter_telemetry || adapter_telemetry->temperature_celsius != 65.0 ||
        adapter_result.candidates_tested != 2U || adapter_candidates != 1U ||
        adapter_groups != 2U) {
        std::cerr << "host adapter did not preserve provider operations\n";
        return EXIT_FAILURE;
    }
    bool callback_exception_preserved = false;
    try {
        (void)backend->search(0U, 2U, target, ThrowingCandidateCollector{});
    } catch (const std::runtime_error& error) {
        callback_exception_preserved =
            std::string_view(error.what()) == "intentional callback failure";
    }
    if (!callback_exception_preserved) {
        std::cerr << "host adapter did not preserve callback exception context\n";
        return EXIT_FAILURE;
    }

    struct RejectionCase {
        SearchBehavior behavior;
        std::string_view diagnostic;
    };
    const RejectionCase rejection_cases[] = {
        {SearchBehavior::false_candidate, "reference verifier"},
        {SearchBehavior::duplicate_candidate, "duplicate candidate"},
        {SearchBehavior::wrong_candidate_count, "canonical arithmetic"},
        {SearchBehavior::wrong_match_count, "validated callbacks"},
        {SearchBehavior::excessive_progress, "not strictly increasing"},
        {SearchBehavior::zero_progress, "not strictly increasing"},
        {SearchBehavior::duplicate_progress, "not strictly increasing"},
        {SearchBehavior::regressing_progress, "not strictly increasing"},
    };
    for (const RejectionCase& rejection : rejection_cases) {
        search_behavior = rejection.behavior;
        bool rejected = false;
        try {
            unsigned candidates = 0U;
            std::uint64_t groups = 0U;
            static_cast<void>(backend->search(
                0U, 2U, target, CandidateCollector{&candidates},
                ProgressCollector{&groups}));
        } catch (const std::runtime_error& error) {
            rejected = std::string_view(error.what()).find(
                           rejection.diagnostic) != std::string_view::npos;
        }
        if (!rejected) {
            std::cerr << "host adapter accepted invalid provider evidence: "
                      << rejection.diagnostic << '\n';
            return EXIT_FAILURE;
        }
    }
    search_behavior = SearchBehavior::valid;
    std::cout << "keysearcher GPU-provider ABI tests passed\n";
    return EXIT_SUCCESS;
}
