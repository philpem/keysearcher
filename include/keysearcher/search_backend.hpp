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
#include <string>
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
    // Identifies the backend algorithm and kernel interface independently of
    // the enclosing worker release.
    virtual std::string_view backend_version() const noexcept = 0;
    // Non-secret identity for settings which can affect backend correctness.
    // A changed value causes the server to require fresh diagnostics.
    virtual std::string_view configuration_fingerprint() const noexcept = 0;
    virtual std::uint64_t benchmark() const = 0;
    virtual SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const cmd05::Output& target,
        const CandidateCallback& candidate_callback,
        const ProgressCallback& progress_callback = {}) const = 0;
};

/* CPU priority applies only to threads performing search work. Worker control,
 * network and checkpoint orchestration retain normal process priority. */
std::unique_ptr<SearchBackend> make_cpu_backend(
    unsigned thread_count = 1U, bool idle_priority = false);

}  // namespace keysearcher

#endif
