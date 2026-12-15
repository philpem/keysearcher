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
#include <optional>
#include <string>
#include <string_view>

namespace keysearcher {

using CandidateCallback = std::function<void(const cmd05::Key&)>;
using ProgressCallback = std::function<void(std::uint64_t groups_completed)>;
using BatchCallback = std::function<void()>;

struct SearchResult {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

/* Read-only accelerator measurements. Providers set only values supported by
 * the selected device and host driver; absent fields are not inferred. */
struct GpuTelemetry {
    std::optional<double> temperature_celsius;
    std::optional<double> power_watts;
    std::optional<double> utilization_percent;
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
    /* Non-GPU backends and GPU devices without a management interface return
     * no sample. Telemetry never participates in search correctness. */
    virtual std::optional<GpuTelemetry> gpu_telemetry() const
    {
        return std::nullopt;
    }
    virtual SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const cmd05::Output& target,
        const CandidateCallback& candidate_callback,
        const ProgressCallback& progress_callback = {},
        const BatchCallback& batch_callback = {}) const = 0;
};

/* CPU priority applies only to threads performing search work. Worker control,
 * network and checkpoint orchestration retain normal process priority. */
std::unique_ptr<SearchBackend> make_cpu_backend(
    unsigned thread_count = 1U, bool idle_priority = false);

}  // namespace keysearcher

#endif
