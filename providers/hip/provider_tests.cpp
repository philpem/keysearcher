/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * ABI and kernel smoke tests for the real HIP shared library. Device-free
 * builds still require normal zero-device discovery; when CI supplies a real
 * or simulated AMD device, deterministic positive and negative searches run
 * through the production provider and kernel paths.
 */
#include <keysearcher/gpu_performance_provider.h>
#include <keysearcher/gpu_provider.h>

#include "fingerprint.hpp"
#include "identity.hpp"
#include "performance_variants.hpp"
#include "result_validation.hpp"
#include "ternary.hpp"
#include "gpu_kernel_smoke.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using ProviderQuery = keysearcher_gpu_status (*)(
    std::uint32_t, keysearcher_gpu_provider_v2*, std::size_t,
    char*, std::size_t);
using PerformanceProviderQuery = keysearcher_gpu_status (*)(
    std::uint32_t, void*, std::size_t, char*, std::size_t);

class HipKernelSmokeRunner final
    : public keysearcher::test::GpuKernelSearchRunner {
public:
    HipKernelSmokeRunner(const keysearcher_gpu_provider_v2& provider,
                         std::uint32_t device_index)
        : provider_(provider)
    {
        std::array<char, 512U> error{};
        const keysearcher_gpu_status status = provider_.create_device(
            device_index, &device_, error.data(), error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK || device_ == nullptr) {
            throw std::runtime_error(
                "create HIP smoke-test device failed: " +
                std::string(error.data()));
        }
    }

    ~HipKernelSmokeRunner() override
    {
        provider_.destroy_device(device_);
    }

    HipKernelSmokeRunner(const HipKernelSmokeRunner&) = delete;
    HipKernelSmokeRunner& operator=(const HipKernelSmokeRunner&) = delete;

    keysearcher::test::GpuKernelSearchEvidence search(
        std::uint64_t first_group, std::uint64_t end_group,
        const keysearcher::cmd05::Output& target) override
    {
        keysearcher::test::GpuKernelSearchEvidence evidence;
        keysearcher_gpu_search_request_v1 request{};
        request.struct_size = sizeof(request);
        request.first_group = first_group;
        request.end_group = end_group;
        std::copy(target.begin(), target.end(), std::begin(request.target));
        const keysearcher_gpu_callbacks_v2 callbacks{
            sizeof(keysearcher_gpu_callbacks_v2), &evidence,
            collect_candidate, collect_progress, batch_complete,
        };
        keysearcher_gpu_search_result_v1 result{};
        result.struct_size = sizeof(result);
        std::array<char, 512U> error{};
        const keysearcher_gpu_status status = provider_.search(
            device_, &request, &callbacks, &result,
            error.data(), error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            throw std::runtime_error(
                "HIP smoke-test search failed: " +
                std::string(error.data()));
        }
        evidence.candidates_tested = result.candidates_tested;
        evidence.candidates_found = result.candidates_found;
        return evidence;
    }

private:
    static keysearcher_gpu_status collect_candidate(
        void* context, const std::uint8_t candidate[7])
    {
        try {
            auto& evidence = *static_cast<
                keysearcher::test::GpuKernelSearchEvidence*>(context);
            keysearcher::cmd05::Key key{};
            std::copy_n(candidate, key.size(), key.begin());
            evidence.candidates.push_back(key);
            return KEYSEARCHER_GPU_STATUS_OK;
        } catch (...) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
    }

    static keysearcher_gpu_status collect_progress(
        void* context, std::uint64_t groups_completed)
    {
        try {
            auto& evidence = *static_cast<
                keysearcher::test::GpuKernelSearchEvidence*>(context);
            evidence.progress.push_back(groups_completed);
            return KEYSEARCHER_GPU_STATUS_OK;
        } catch (...) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
    }

    static keysearcher_gpu_status batch_complete(void*)
    {
        return KEYSEARCHER_GPU_STATUS_OK;
    }

    keysearcher_gpu_provider_v2 provider_;
    void* device_ = nullptr;
};

ProviderQuery load_query(void* library)
{
    dlerror();
    void* symbol = dlsym(library, "keysearcher_gpu_provider_query");
    const char* error = dlerror();
    if (error != nullptr || symbol == nullptr) {
        throw std::runtime_error(error == nullptr
            ? "provider query symbol is null" : error);
    }
    static_assert(sizeof(symbol) == sizeof(ProviderQuery));
    ProviderQuery query = nullptr;
    std::memcpy(&query, &symbol, sizeof(query));
    return query;
}

PerformanceProviderQuery load_performance_query(void* library)
{
    dlerror();
    void* symbol = dlsym(
        library, "keysearcher_gpu_performance_provider_query");
    const char* error = dlerror();
    if (error != nullptr || symbol == nullptr) {
        throw std::runtime_error(error == nullptr
            ? "performance-provider query symbol is null" : error);
    }
    static_assert(sizeof(symbol) == sizeof(PerformanceProviderQuery));
    PerformanceProviderQuery query = nullptr;
    std::memcpy(&query, &symbol, sizeof(query));
    return query;
}

void test_identity_policy()
{
    std::array<std::uint8_t, 16U> uuid{};
    uuid[0] = 0x12U;
    uuid[15] = 0xABU;
    if (keysearcher::hip_provider::device_stable_id(uuid, 1U, 2U, 3U) !=
        "hip-120000000000000000000000000000ab") {
        throw std::runtime_error("HIP UUID identity encoding is incorrect");
    }
    uuid.fill(0U);
    if (keysearcher::hip_provider::device_stable_id(
            uuid, 0x1234U, 0x56U, 0x78U) != "hip-pci-1234-56-78") {
        throw std::runtime_error("HIP PCI identity fallback is incorrect");
    }
}

void test_fingerprint_policy()
{
    const std::string long_field(4096U, 'x');
    const std::string first =
        keysearcher::hip_provider::configuration_fingerprint(
            "hip-bitslice-v1", long_field, 70201U, long_field, 128U);
    const std::string repeat =
        keysearcher::hip_provider::configuration_fingerprint(
            "hip-bitslice-v1", long_field, 70201U, long_field, 128U);
    const std::string changed =
        keysearcher::hip_provider::configuration_fingerprint(
            "hip-bitslice-v1", long_field, 70202U, long_field, 128U);
    if (first.size() != 21U || first != repeat || first == changed) {
        throw std::runtime_error(
            "HIP bounded fingerprint is unstable or omits a field");
    }
}

void test_performance_variant_policy()
{
    unsigned production_count = 0U;
    for (std::size_t index = 0U;
         index < keysearcher::hip_provider::kPerformanceVariants.size();
         ++index) {
        const keysearcher::hip_provider::PerformanceVariant& variant =
            keysearcher::hip_provider::kPerformanceVariants[index];
        if (variant.id.empty() || variant.display_name.empty() ||
            variant.work_group_size == 0U ||
            !keysearcher::hip_provider::find_performance_variant(variant.id)) {
            throw std::runtime_error(
                "HIP performance-variant metadata is incomplete");
        }
        production_count += variant.production ? 1U : 0U;
        for (std::size_t earlier = 0U; earlier < index; ++earlier) {
            if (keysearcher::hip_provider::kPerformanceVariants[earlier].id ==
                variant.id) {
                throw std::runtime_error(
                    "HIP performance-variant IDs are not unique");
            }
        }
    }
    if (production_count != 1U) {
        throw std::runtime_error(
            "HIP must expose exactly one production performance variant");
    }
}

keysearcher::gpu::FibreMatch valid_test_match(
    const keysearcher::gpu::FibreDomain& domain,
    const keysearcher::gpu::FibreWork& work)
{
    keysearcher::gpu::FibreMatch match{};
    match.group = work.group;
    match.candidate = work.first_candidate;
    const keysearcher::cmd05::Key key =
        keysearcher::gpu::key_for_work_candidate(domain, work, 0U);
    std::copy(key.begin(), key.end(), std::begin(match.key));
    return match;
}

void require_invalid_matches(
    const keysearcher::gpu::FibreDomain& domain,
    const std::vector<keysearcher::gpu::FibreWork>& work,
    std::vector<keysearcher::gpu::FibreMatch> matches,
    const char* description)
{
    bool rejected = false;
    try {
        (void)keysearcher::hip_provider::validate_matches(
            domain, work, matches.data(), matches.size());
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    if (!rejected) {
        throw std::runtime_error(std::string("HIP accepted ") + description);
    }
}

void test_result_validation_policy()
{
    std::vector<std::vector<std::uint8_t>> positions(7U);
    for (auto& position : positions) {
        position.push_back(0U);
    }
    const keysearcher::gpu::FibreDomain domain =
        keysearcher::gpu::build_fibre_domain(positions);
    keysearcher::gpu::FibreWorkSource source(domain, 0U, 1U);
    keysearcher::gpu::FibreWork item{};
    if (!source.next(&item, 1U)) {
        throw std::runtime_error("HIP validation fixture produced no work");
    }
    const std::vector<keysearcher::gpu::FibreWork> work{item};
    const keysearcher::gpu::FibreMatch valid = valid_test_match(domain, item);

    std::vector<keysearcher::gpu::FibreMatch> valid_records{valid};
    const std::vector<keysearcher::cmd05::Key> keys =
        keysearcher::hip_provider::validate_matches(
            domain, work, valid_records.data(), valid_records.size());
    if (keys.size() != 1U) {
        throw std::runtime_error("HIP rejected a valid match record");
    }

    require_invalid_matches(domain, work, {valid, valid},
                            "duplicate match records");
    keysearcher::gpu::FibreMatch outside = valid;
    ++outside.group;
    require_invalid_matches(domain, work, {outside},
                            "a match outside the launched work");
    keysearcher::gpu::FibreMatch malformed = valid;
    malformed.key[0] ^= 1U;
    require_invalid_matches(domain, work, {malformed},
                            "a malformed match key");
}

template <unsigned TruthTable>
bool test_ternary_tables()
{
    constexpr std::uint32_t kInput2 = 0xF0U;
    constexpr std::uint32_t kInput1 = 0xCCU;
    constexpr std::uint32_t kInput0 = 0xAAU;
    const std::uint32_t actual =
        keysearcher::hip_provider::portable_ternary<
            static_cast<std::uint8_t>(TruthTable)>(
                kInput2, kInput1, kInput0) & 0xFFU;
    if (actual != TruthTable) {
        std::cerr << "HIP ternary table " << TruthTable << " produced "
                  << actual << '\n';
        return false;
    }
    if constexpr (TruthTable == 255U) {
        return true;
    } else {
        return test_ternary_tables<TruthTable + 1U>();
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "usage: hip_provider_tests PROVIDER\n";
        return EXIT_FAILURE;
    }
    if (!test_ternary_tables<0U>()) {
        return EXIT_FAILURE;
    }

    try {
        test_identity_policy();
        test_fingerprint_policy();
        test_performance_variant_policy();
        test_result_validation_policy();
    } catch (const std::exception& cause) {
        std::cerr << cause.what() << '\n';
        return EXIT_FAILURE;
    }

    void* library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (library == nullptr) {
        std::cerr << "cannot load HIP provider: " << dlerror() << '\n';
        return EXIT_FAILURE;
    }

    try {
        const ProviderQuery query = load_query(library);
        const PerformanceProviderQuery performance_query =
            load_performance_query(library);
        std::array<char, 512U> error{};
        keysearcher_gpu_provider_v2 provider{};
        if (query(KEYSEARCHER_GPU_PROVIDER_ABI_V2 + 1U, &provider,
                  sizeof(provider), error.data(), error.size()) !=
                KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
            error.front() == '\0') {
            throw std::runtime_error(
                "HIP provider accepted an unsupported ABI without a diagnostic");
        }

        error.fill('\0');
        if (query(KEYSEARCHER_GPU_PROVIDER_ABI_V2, &provider,
                  sizeof(provider), error.data(), error.size()) !=
                KEYSEARCHER_GPU_STATUS_OK ||
            provider.struct_size < sizeof(provider) ||
            provider.abi_version != KEYSEARCHER_GPU_PROVIDER_ABI_V2 ||
            std::strcmp(provider.provider_name, "hip") != 0 ||
            std::strcmp(provider.provider_version, "hip-bitslice-v1") != 0 ||
            provider.enumerate_device == nullptr ||
            provider.create_device == nullptr ||
            provider.destroy_device == nullptr ||
            provider.configuration_fingerprint == nullptr ||
            provider.benchmark == nullptr || provider.search == nullptr ||
            provider.telemetry == nullptr) {
            throw std::runtime_error("HIP provider returned an invalid ABI table");
        }

        keysearcher_gpu_performance_provider_v2 performance{};
        error.fill('\0');
        if (performance_query(
                KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2,
                &performance, sizeof(performance), error.data(),
                error.size()) != KEYSEARCHER_GPU_STATUS_OK ||
            performance.struct_size < sizeof(performance) ||
            performance.abi_version !=
                KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2 ||
            performance.enumerate_variant == nullptr ||
            performance.create_variant_device == nullptr ||
            performance.describe_variant == nullptr ||
            performance.benchmark_variant == nullptr) {
            throw std::runtime_error(
                "HIP provider returned an invalid performance ABI table");
        }

        keysearcher_gpu_device_info_v1 invalid{};
        if (provider.enumerate_device(0U, &invalid, error.data(), error.size()) !=
                KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT) {
            throw std::runtime_error(
                "HIP enumeration accepted a short output structure");
        }

        keysearcher_gpu_device_info_v1 device{};
        device.struct_size = sizeof(device);
        error.fill('\0');
        const keysearcher_gpu_status discovery = provider.enumerate_device(
            0U, &device, error.data(), error.size());
        if (discovery == KEYSEARCHER_GPU_STATUS_OK) {
            HipKernelSmokeRunner runner(provider, device.provider_device_index);
            keysearcher::test::run_gpu_kernel_smoke(runner, "HIP");
        } else if (discovery != KEYSEARCHER_GPU_STATUS_END) {
            throw std::runtime_error(
                "HIP device discovery failed: " +
                std::string(error.data()));
        }
    } catch (const std::exception& cause) {
        (void)dlclose(library);
        std::cerr << cause.what() << '\n';
        return EXIT_FAILURE;
    }

    (void)dlclose(library);
    std::cout << "HIP provider ABI tests passed";
    std::cout << " (kernel smoke ran when a device was available)\n";
    return EXIT_SUCCESS;
}
