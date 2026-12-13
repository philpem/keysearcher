/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Common worker-facing contract for CPU, CUDA and FPGA search engines. A
 * backend exhausts complete canonical fibre intervals, reports every matching
 * key synchronously, and checkpoints only fully completed fibre groups.
 */
#ifndef KEYSEARCHER_SEARCH_BACKEND_HPP
#define KEYSEARCHER_SEARCH_BACKEND_HPP

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string_view>

namespace keysearcher {

using CandidateCallback = std::function<void(const cmd05::Key&)>;
using ProgressCallback = std::function<void(std::uint64_t groups_completed)>;

struct SearchResult {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

class SearchBackend {
public:
    virtual ~SearchBackend() = default;

    // Stable protocol identifier retained with executor reputation and results.
    virtual std::string_view kind() const noexcept = 0;
    virtual std::uint64_t benchmark() const = 0;
    virtual SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const cmd05::Output& target,
        const CandidateCallback& candidate_callback,
        const ProgressCallback& progress_callback = {}) const = 0;
};

std::unique_ptr<SearchBackend> make_cpu_backend(unsigned thread_count = 1U);
std::unique_ptr<SearchBackend> make_cuda_backend();

}  // namespace keysearcher

#endif
