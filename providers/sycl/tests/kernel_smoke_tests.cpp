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

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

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

void check_first_round_cache(SyclKernelSmokeRunner& runner)
{
    /* Verify cache invalidation across adjacent canonical groups with
     * distinct round-23 outputs. */
    const std::uint64_t base_group = keysearcher::cmd05::encode_fibre_group(
        keysearcher::cmd05::Key{0xFFU, 0xFFU, 0xFFU, 0x00U, 0xFFU, 0xFFU, 0xFFU});
    std::uint64_t transition_group = 0U;
    bool found_transition = false;
    for (std::uint64_t offset = 0U; offset < 255U; ++offset) {
        const keysearcher::cmd05::Key first =
            keysearcher::cmd05::key_for_ordinal(base_group + offset, 0U);
        const keysearcher::cmd05::Key second =
            keysearcher::cmd05::key_for_ordinal(base_group + offset + 1U, 0U);
        if (keysearcher::cmd05::first_round_output(first) !=
            keysearcher::cmd05::first_round_output(second)) {
            transition_group = base_group + offset;
            found_transition = true;
            break;
        }
    }
    if (!found_transition) {
        throw std::runtime_error(
            "could not find adjacent groups with distinct round-23 outputs");
    }

    const keysearcher::cmd05::Key second_key =
        keysearcher::cmd05::key_for_ordinal(transition_group + 1U, 0U);
    const keysearcher::cmd05::Output second_target =
        keysearcher::cmd05::transform(second_key);
    const keysearcher::test::GpuKernelSearchEvidence transition_evidence =
        runner.search(transition_group, transition_group + 2U, second_target);
    if (transition_evidence.candidates_tested != 2U ||
        transition_evidence.candidates_found != 1U ||
        transition_evidence.candidates !=
            std::vector<keysearcher::cmd05::Key>{second_key}) {
        throw std::runtime_error(
            "SYCL first-round cache failed to refresh across group boundary");
    }

    /* Verify cache reuse across multiple 4,096-candidate work records in one
     * fibre: pair sums (0, 40, 99) give 1 * 41 * 100 = 4,100 candidates, so
     * ordinal 4,098 lies in the second work record. */
    const std::uint64_t multi_record_group =
        keysearcher::cmd05::encode_fibre_group(keysearcher::cmd05::Key{
            0x00U, 0x00U, 0x00U, 0x00U, 0x63U, 0x28U, 0x00U});
    if (keysearcher::cmd05::fibre_size(multi_record_group) != 4100U) {
        throw std::runtime_error(
            "SYCL multi-record smoke fibre size disagrees with canonical count");
    }
    const keysearcher::cmd05::Key second_record_key =
        keysearcher::cmd05::key_for_ordinal(multi_record_group, 4098U);
    const keysearcher::cmd05::Output second_record_target =
        keysearcher::cmd05::transform(second_record_key);
    const keysearcher::test::GpuKernelSearchEvidence multi_evidence =
        runner.search(multi_record_group, multi_record_group + 1U,
                      second_record_target);
    if (multi_evidence.candidates_tested != 4100U ||
        multi_evidence.candidates_found != multi_evidence.candidates.size() ||
        std::find(multi_evidence.candidates.begin(),
                  multi_evidence.candidates.end(),
                  second_record_key) == multi_evidence.candidates.end()) {
        throw std::runtime_error(
            "SYCL first-round cache failed on second work record of a fibre");
    }
}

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
        /* Exercise the production 59-gate deferred round-7 SLM-key layout. */
        {
            SyclKernelSmokeRunner runner(
                keysearcher::sycl_provider::SyclBackend::create_for_kernel_test(
                    keysearcher::sycl_provider::KernelVariant::
                        slm_native59_round7_64));
            keysearcher::test::run_gpu_kernel_smoke(runner, "SYCL-slm-round7");
            check_first_round_cache(runner);
        }
        /* Exercise the 128-GRF compact SLM key+data deferred round-7 layout. */
        {
            SyclKernelSmokeRunner compact_runner(
                keysearcher::sycl_provider::SyclBackend::create_for_kernel_test(
                    keysearcher::sycl_provider::KernelVariant::
                        slm_key_data_native59_compact_round7_64));
            keysearcher::test::run_gpu_kernel_smoke(
                compact_runner, "SYCL-slm-key-data-compact");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "SYCL production-layout kernel smoke tests passed\n";
    return EXIT_SUCCESS;
}
