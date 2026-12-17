/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Backend-neutral contract for small GPU-kernel correctness tests. Provider
 * tests adapt their production search path to this interface; the shared test
 * implementation then compares complete small fibres with the portable CMD05
 * reference without depending on vendor runtime types.
 */
#ifndef KEYSEARCHER_TESTS_GPU_KERNEL_SMOKE_HPP
#define KEYSEARCHER_TESTS_GPU_KERNEL_SMOKE_HPP

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <string_view>
#include <vector>

namespace keysearcher::test {

struct GpuKernelSearchEvidence {
    std::uint64_t candidates_tested = 0U;
    std::uint64_t candidates_found = 0U;
    std::vector<cmd05::Key> candidates;
    std::vector<std::uint64_t> progress;
};

class GpuKernelSearchRunner {
public:
    virtual ~GpuKernelSearchRunner() = default;

    virtual GpuKernelSearchEvidence search(
        std::uint64_t first_group, std::uint64_t end_group,
        const cmd05::Output& target) = 0;
};

/* Run deterministic non-zero positive and proven-negative searches through a
 * provider's production kernel path. Throws std::runtime_error with backend,
 * vector and expected-result context on any disagreement. */
void run_gpu_kernel_smoke(GpuKernelSearchRunner& runner,
                          std::string_view backend_name);

}  // namespace keysearcher::test

#endif
