/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Execute the production SYCL kernel's SLM layout and work-group geometry on
 * the process-selected device, then compare complete small fibres with the
 * portable reference. CI selects oneAPI's CPU OpenCL runtime, which rejects
 * the production kernel's GPU-only automatic GRF option; Intel Level Zero
 * hardware can run the same executable with an explicit kernel variant.
 */
#include "engine.hpp"
#include "gpu_kernel_smoke.hpp"

#include <sycl/sycl.hpp>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <utility>

namespace {

class CandidateCollector {
public:
    explicit CandidateCollector(
        keysearcher::test::GpuKernelSearchEvidence& evidence)
        : evidence_(evidence)
    {
    }

    bool operator()(const keysearcher::cmd05::Key& candidate) const
    {
        evidence_.candidates.push_back(candidate);
        return true;
    }

private:
    keysearcher::test::GpuKernelSearchEvidence& evidence_;
};

class ProgressCollector {
public:
    explicit ProgressCollector(
        keysearcher::test::GpuKernelSearchEvidence& evidence)
        : evidence_(evidence)
    {
    }

    bool operator()(std::uint64_t completed_groups) const
    {
        evidence_.progress.push_back(completed_groups);
        return true;
    }

private:
    keysearcher::test::GpuKernelSearchEvidence& evidence_;
};

class SyclKernelSmokeRunner final
    : public keysearcher::test::GpuKernelSearchRunner {
public:
    explicit SyclKernelSmokeRunner(
        std::unique_ptr<keysearcher::sycl_provider::SyclBackend> backend)
        : backend_(std::move(backend))
    {
    }

    keysearcher::test::GpuKernelSearchEvidence search(
        std::uint64_t first_group, std::uint64_t end_group,
        const keysearcher::cmd05::Output& target) override
    {
        keysearcher::test::GpuKernelSearchEvidence evidence;
        const keysearcher::sycl_provider::SearchResult result =
            backend_->search(first_group, end_group, target,
                             CandidateCollector(evidence),
                             ProgressCollector(evidence), {});
        evidence.candidates_tested = result.candidates_tested;
        evidence.candidates_found = result.candidates_found;
        return evidence;
    }

private:
    std::unique_ptr<keysearcher::sycl_provider::SyclBackend> backend_;
};

bool any_sycl_device()
{
    try {
        return !sycl::device::get_devices().empty();
    } catch (const sycl::exception& error) {
        std::cout << "SYCL kernel smoke skipped: " << error.what() << '\n';
        return false;
    }
}

}  // namespace

int main()
{
    if (!any_sycl_device()) {
        std::cout << "SYCL kernel smoke skipped: no selected SYCL device\n";
        return 77;
    }

    try {
        SyclKernelSmokeRunner runner(
            keysearcher::sycl_provider::SyclBackend::create_for_kernel_test());
        keysearcher::test::run_gpu_kernel_smoke(runner, "SYCL");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "SYCL production-layout kernel smoke tests passed\n";
    return EXIT_SUCCESS;
}
