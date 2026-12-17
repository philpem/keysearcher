/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Physical Apple GPU smoke test for the production Metal engine. The shared
 * GPU smoke contract runs deterministic positive and proven-negative vectors
 * through the real Metal command queue, including a partial second bitslice
 * word. Expected results are independently enumerated by the portable CMD05
 * reference implementation.
 */
#include "gpu_kernel_smoke.hpp"
#include "metal/engine.hpp"

#include <exception>
#include <iostream>

namespace {

class MetalSmokeRunner final : public keysearcher::test::GpuKernelSearchRunner {
public:
    explicit MetalSmokeRunner(std::uint32_t provider_index)
        : engine_(provider_index)
    {
    }

    keysearcher::test::GpuKernelSearchEvidence search(
        std::uint64_t first_group, std::uint64_t end_group,
        const keysearcher::cmd05::Output& target) override
    {
        keysearcher::test::GpuKernelSearchEvidence evidence;
        const keysearcher::metal_backend::SearchResult result = engine_.search(
            first_group, end_group, target,
            [&](const keysearcher::cmd05::Key& candidate) {
                evidence.candidates.push_back(candidate);
                return true;
            },
            [&](std::uint64_t completed) {
                evidence.progress.push_back(completed);
                return true;
            },
            []() { return true; });
        evidence.candidates_tested = result.candidates_tested;
        evidence.candidates_found = result.candidates_found;
        return evidence;
    }

private:
    keysearcher::metal_backend::MetalEngine engine_;
};

}  // namespace

int main()
{
    const keysearcher::metal_backend::DiscoveryResult discovery =
        keysearcher::metal_backend::discover_devices();
    if (discovery.devices.empty()) {
        std::cout << "Metal device unavailable; physical kernel test skipped\n";
        return 77;
    }

    try {
        MetalSmokeRunner runner(discovery.devices.front().provider_index);
        keysearcher::test::run_gpu_kernel_smoke(runner, "Metal");
    } catch (const std::exception& error) {
        std::cerr << "metal kernel test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "Metal Apple" << discovery.devices.front().apple_family
              << " kernel smoke passed on "
              << discovery.devices.front().display_name << '\n';
    return 0;
}
