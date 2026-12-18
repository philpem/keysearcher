/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA backend contract tests. Hosts without a working CUDA device skip at
 * runtime. On hardware, the tests cover both short multi-fibre intervals and a
 * maximum-size fibre split across several kernel launches. Candidate evidence,
 * canonical accounting and completed-fibre progress are checked independently.
 */
#include <keysearcher/cuda_backend.hpp>

#include "gpu_kernel_smoke.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct SearchEvidence {
    keysearcher::SearchResult result{};
    std::vector<keysearcher::cmd05::Key> matches;
    std::vector<std::uint64_t> progress;
};

class CudaSmokeRunner final : public keysearcher::test::GpuKernelSearchRunner {
public:
    explicit CudaSmokeRunner(const keysearcher::SearchBackend& backend)
        : backend_(backend)
    {
    }

    keysearcher::test::GpuKernelSearchEvidence search(
        std::uint64_t first_group, std::uint64_t end_group,
        const keysearcher::cmd05::Output& target) override
    {
        keysearcher::test::GpuKernelSearchEvidence evidence;
        const keysearcher::SearchResult result = backend_.search(
            first_group, end_group, target,
            [&](const keysearcher::cmd05::Key& candidate) {
                evidence.candidates.push_back(candidate);
            },
            [&](std::uint64_t completed) {
                evidence.progress.push_back(completed);
            });
        evidence.candidates_tested = result.candidates_tested;
        evidence.candidates_found = result.candidates_found;
        return evidence;
    }

private:
    const keysearcher::SearchBackend& backend_;
};

class CandidateCollector {
public:
    explicit CandidateCollector(SearchEvidence& evidence) : evidence_(evidence) {}

    void operator()(const keysearcher::cmd05::Key& key) const
    {
        evidence_.matches.push_back(key);
    }

private:
    SearchEvidence& evidence_;
};

class ProgressCollector {
public:
    explicit ProgressCollector(SearchEvidence& evidence) : evidence_(evidence) {}

    void operator()(std::uint64_t completed_groups) const
    {
        evidence_.progress.push_back(completed_groups);
    }

private:
    SearchEvidence& evidence_;
};

SearchEvidence search_with_evidence(
    const keysearcher::SearchBackend& backend, std::uint64_t first_group,
    std::uint64_t end_group, const keysearcher::cmd05::Output& target)
{
    SearchEvidence evidence;
    evidence.result = backend.search(
        first_group, end_group, target, CandidateCollector(evidence),
        ProgressCollector(evidence));
    return evidence;
}

void ignore_candidate(const keysearcher::cmd05::Key&)
{
}

void fail_progress(std::uint64_t)
{
    throw std::runtime_error("intentional progress callback failure");
}

bool validate_common_evidence(
    std::string_view scenario, const SearchEvidence& evidence,
    std::uint64_t first_group, std::uint64_t end_group,
    const keysearcher::cmd05::Output& target)
{
    const std::uint64_t expected_candidates =
        keysearcher::cmd05::candidate_count(first_group, end_group);
    if (evidence.result.candidates_tested != expected_candidates) {
        std::cerr << scenario << " tested " << evidence.result.candidates_tested
                  << " candidates; expected " << expected_candidates << '\n';
        return false;
    }
    if (evidence.result.candidates_found != evidence.matches.size()) {
        std::cerr << scenario << " reported "
                  << evidence.result.candidates_found << " matches but delivered "
                  << evidence.matches.size() << " callback(s)\n";
        return false;
    }
    for (const keysearcher::cmd05::Key& match : evidence.matches) {
        if (!keysearcher::cmd05::verifies(match, target)) {
            std::cerr << scenario
                      << " delivered a candidate rejected by the reference model\n";
            return false;
        }
    }

    const std::uint64_t expected_groups = end_group - first_group;
    if (evidence.progress.empty() ||
        evidence.progress.back() != expected_groups) {
        std::cerr << scenario << " finished at completed-fibre progress "
                  << (evidence.progress.empty() ? 0U : evidence.progress.back())
                  << "; expected " << expected_groups << '\n';
        return false;
    }
    for (std::size_t index = 1U; index < evidence.progress.size(); ++index) {
        if (evidence.progress[index] <= evidence.progress[index - 1U]) {
            std::cerr << scenario << " progress regressed or repeated from "
                      << evidence.progress[index - 1U] << " to "
                      << evidence.progress[index] << '\n';
            return false;
        }
    }
    return true;
}

bool test_single_candidate_boundary(const keysearcher::SearchBackend& backend)
{
    const keysearcher::cmd05::Key expected_key{};
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(expected_key);
    const SearchEvidence evidence = search_with_evidence(backend, 0U, 1U, target);
    if (!validate_common_evidence("single-candidate CUDA fibre", evidence, 0U,
                                  1U, target) ||
        evidence.matches.size() != 1U || evidence.matches.front() != expected_key) {
        std::cerr << "single-candidate CUDA fibre disagrees with reference model\n";
        return false;
    }

    /* An empty progress callback is valid for diagnostics. It must not change
     * candidate reporting or accounting. */
    SearchEvidence no_progress;
    no_progress.result =
        backend.search(0U, 1U, target, CandidateCollector(no_progress));
    if (no_progress.result.candidates_tested != 1U ||
        no_progress.result.candidates_found != no_progress.matches.size() ||
        no_progress.matches.size() != 1U ||
        no_progress.matches.front() != expected_key) {
        std::cerr << "CUDA search without progress callback disagrees with "
                     "reference model\n";
        return false;
    }
    return true;
}

bool test_small_multi_fibre_interval(const keysearcher::SearchBackend& backend)
{
    /* Groups on either side of this coordinate boundary contain one and two
     * candidates. The interval checks completed-fibre accounting without the
     * launch splitting exercised by the maximum-size case below. */
    constexpr std::uint64_t kFirstGroup = 255U;
    constexpr std::uint64_t kEndGroup = 257U;
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(keysearcher::cmd05::Key{});
    const SearchEvidence evidence =
        search_with_evidence(backend, kFirstGroup, kEndGroup, target);
    return validate_common_evidence("small multi-fibre CUDA interval", evidence,
                                    kFirstGroup, kEndGroup, target);
}

bool test_maximum_multi_launch_fibre(const keysearcher::SearchBackend& backend)
{
    const keysearcher::cmd05::Key expected_key = {
        0x80U, 0x80U, 0x80U, 0x42U, 0x7FU, 0x7FU, 0x7FU,
    };
    const std::uint64_t group =
        keysearcher::cmd05::encode_fibre_group(expected_key);
    if (keysearcher::cmd05::fibre_size(group) !=
        keysearcher::cmd05::kMaximumFibreSize) {
        std::cerr << "CUDA maximum-fibre fixture has the wrong size\n";
        return false;
    }

    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(expected_key);
    const SearchEvidence evidence =
        search_with_evidence(backend, group, group + 1U, target);
    if (!validate_common_evidence("maximum multi-launch CUDA fibre", evidence,
                                  group, group + 1U, target) ||
        std::find(evidence.matches.begin(), evidence.matches.end(), expected_key) ==
            evidence.matches.end()) {
        std::cerr << "maximum multi-launch CUDA fibre missed its expected key\n";
        return false;
    }
    if (evidence.progress != std::vector<std::uint64_t>{1U}) {
        std::cerr << "maximum multi-launch CUDA fibre published progress before "
                     "the fibre completed\n";
        return false;
    }
    return true;
}

bool test_callback_failure_releases_device_memory(
    const keysearcher::SearchBackend& backend)
{
    constexpr unsigned kFailureCount = 16U;
    constexpr std::size_t kAllocatorTolerance = 2U * 1024U * 1024U;
    constexpr std::string_view kExpectedFailure =
        "intentional progress callback failure";
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(keysearcher::cmd05::Key{});

    std::size_t free_before = 0U;
    std::size_t total_memory = 0U;
    if (cudaMemGetInfo(&free_before, &total_memory) != cudaSuccess) {
        std::cerr << "cannot inspect CUDA memory before failure test\n";
        return false;
    }
    for (unsigned failure = 0U; failure < kFailureCount; ++failure) {
        try {
            backend.search(
                255U, 257U, target, ignore_candidate, fail_progress);
            std::cerr << "CUDA search ignored a progress callback failure\n";
            return false;
        } catch (const std::runtime_error& error) {
            if (error.what() != kExpectedFailure) {
                std::cerr << "CUDA callback failure changed diagnostic: "
                          << error.what() << '\n';
                return false;
            }
        }
    }

    std::size_t free_after = 0U;
    if (cudaMemGetInfo(&free_after, &total_memory) != cudaSuccess) {
        std::cerr << "cannot inspect CUDA memory after failure test\n";
        return false;
    }
    if (free_before > free_after + kAllocatorTolerance) {
        std::cerr << "CUDA callback failures leaked "
                  << (free_before - free_after) << " bytes of device memory\n";
        return false;
    }
    return true;
}

bool test_blocking_synchronization_policy()
{
    unsigned flags = 0U;
    const cudaError_t status = cudaGetDeviceFlags(&flags);
    if (status != cudaSuccess) {
        std::cerr << "cannot inspect CUDA synchronization policy: "
                  << cudaGetErrorString(status) << '\n';
        return false;
    }
    if ((flags & cudaDeviceScheduleMask) != cudaDeviceScheduleBlockingSync) {
        std::cerr << "CUDA backend did not enable blocking synchronization\n";
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    const keysearcher::CudaDiscoveryResult discovery =
        keysearcher::discover_cuda_devices();
    if (discovery.devices.empty()) {
        std::cout << "CUDA search test skipped: no usable CUDA device\n";
        return 77;
    }
    const keysearcher::CudaDeviceInfo& device = discovery.devices.front();
    if (device.stable_id.rfind("cuda-", 0U) != 0U ||
        device.stable_id.size() != 37U || device.display_name.empty()) {
        std::cerr << "CUDA discovery did not provide stable device identity\n";
        return EXIT_FAILURE;
    }

    const std::unique_ptr<keysearcher::SearchBackend> backend =
        keysearcher::make_cuda_backend(device.device_index);
    if (backend->kind() != "cuda" || backend->backend_version().empty() ||
        backend->configuration_fingerprint().empty()) {
        std::cerr << "CUDA backend exposes incomplete protocol identity\n";
        return EXIT_FAILURE;
    }

    try {
        CudaSmokeRunner smoke_runner(*backend);
        keysearcher::test::run_gpu_kernel_smoke(smoke_runner, "CUDA");
    } catch (const std::exception& error) {
        std::cerr << "CUDA GPU kernel smoke failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }

    if (!test_blocking_synchronization_policy() ||
        !test_single_candidate_boundary(*backend) ||
        !test_small_multi_fibre_interval(*backend) ||
        !test_maximum_multi_launch_fibre(*backend) ||
        !test_callback_failure_releases_device_memory(*backend)) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
