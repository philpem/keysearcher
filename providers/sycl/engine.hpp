/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Intel SYCL provider engine interface. Vendor runtime objects are hidden in
 * the implementation so the C ABI translation layer remains ordinary C++ and
 * no SYCL type or exception crosses the provider boundary.
 */
#pragma once

#include <keysearcher/cmd05.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace keysearcher::sycl_provider {

inline constexpr std::string_view kProviderName = "sycl";
inline constexpr std::string_view kProviderVersion = "sycl-bitslice-v1";

struct DeviceInfo {
    std::uint32_t provider_index;
    std::string stable_id;
    std::string display_name;
};

struct DiscoveryResult {
    std::vector<DeviceInfo> devices;
    std::vector<std::string> warnings;
};

struct SearchResult {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

/* The performance ABI enumerates the production kernel and diagnostic
 * alternatives. Campaign work always constructs the production variant
 * through the ordinary provider ABI; the optional performance sidecar may
 * construct every variant for correctness qualification and measurement. */
enum class KernelVariant : std::uint32_t {
    production_slm_native59_round7_64_auto_grf,
    private_native59_round7_64_auto_grf,
    slm_key_data_native59_compact_round7_64,
    esimd_bfn59_slm_key_data_round7_256grf,
    legacy_slm_plane_major_64_auto_grf,
    slm_native59_round7_64,
};

struct PerformanceVariant {
    KernelVariant kernel;
    std::string_view id;
    std::string_view display_name;
    std::uint32_t work_group_size;
    bool production;
};

const std::array<PerformanceVariant, 6>& performance_variants() noexcept;
const PerformanceVariant* find_performance_variant(
    std::string_view id) noexcept;

using CandidateCallback = std::function<bool(const cmd05::Key&)>;
using ProgressCallback = std::function<bool(std::uint64_t)>;
using BatchCallback = std::function<bool()>;

class CallbackFailure final : public std::runtime_error {
public:
    explicit CallbackFailure(std::string operation)
        : std::runtime_error(std::move(operation) + " callback failed")
    {
    }
};

DiscoveryResult discover_devices();

class SyclBackend {
public:
    explicit SyclBackend(
        std::uint32_t provider_index,
        KernelVariant variant =
            KernelVariant::production_slm_native59_round7_64_auto_grf);
    ~SyclBackend();
    SyclBackend(const SyclBackend&) = delete;
    SyclBackend& operator=(const SyclBackend&) = delete;

    std::string_view configuration_fingerprint() const noexcept;
    std::uint64_t benchmark();
    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback& batch_callback);

    /* Construct a kernel engine on the SYCL device selected by the process
     * environment. This bypasses Intel Level Zero discovery exclusively for
     * provider-private kernel tests. The default retains the production SLM
     * layout and work-group size but omits automatic GRF selection, whose
     * GPU-only backend option is rejected by the CPU OpenCL test compiler. */
    static std::unique_ptr<SyclBackend> create_for_kernel_test(
        KernelVariant variant = KernelVariant::slm_native59_round7_64);

private:
    struct KernelTestDevice {};
    SyclBackend(KernelTestDevice, KernelVariant variant);

    class Implementation;
    std::unique_ptr<Implementation> implementation_;
};

}  // namespace keysearcher::sycl_provider
