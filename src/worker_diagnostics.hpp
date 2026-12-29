/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Backend discovery, construction and diagnostic execution for worker modes.
 * This module translates executor configuration into concrete backends and
 * owns human-readable startup, benchmark, telemetry and offline-test reports.
 */
#ifndef KEYSEARCHER_WORKER_DIAGNOSTICS_HPP
#define KEYSEARCHER_WORKER_DIAGNOSTICS_HPP

#include <keysearcher/backend_self_test.hpp>
#include <keysearcher/cpu_search.hpp>
#include <keysearcher/search_backend.hpp>

#include "executor_config.hpp"
#include "gpu_provider_registry.hpp"
#include "operator_log.hpp"
#include "worker_cli.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher::worker {

struct ExecutorPresentation {
    std::string stable_id;
    std::string display_name;
    std::string hardware_model;
    unsigned compute_major = 0U;
    unsigned compute_minor = 0U;
};

/* Discover compiled-in and allowlisted dynamic providers. The returned
 * registry owns provider libraries and must outlive all created backends. */
GpuProviderRegistry discover_gpu_providers();
/* Construct the concrete backend selected by an executor specification. */
std::unique_ptr<SearchBackend> make_backend(
    const ExecutorSpec& executor,
    const GpuProviderRegistry& gpu_providers,
    std::optional<CpuImplementation> cpu_implementation = std::nullopt);
ExecutorPresentation describe_executor(
    const ExecutorSpec& executor,
    const std::vector<DiscoveredGpu>& discovered_gpus);

/* Run and present startup qualification operations. Progress is delayed so
 * fast checks remain quiet while slow hardware remains visibly active. */
std::uint64_t benchmark_backend(OperatorLog& log, std::string_view context,
                                const SearchBackend& backend,
                                std::string_view display_name);
std::string self_test_summary(
    std::string_view stable_id, const SearchBackend& backend,
    const BackendSelfTestReport& report);
std::string randomized_self_test_summary(
    const BackendSelfTestReport& report);
void report_startup_diagnostic(
    OperatorLog& log, const ExecutorSpec& executor,
    const ExecutorPresentation& presentation);
void report_fpga_capabilities(
    OperatorLog& log, const ExecutorSpec& executor,
    const ExecutorPresentation& presentation, const SearchBackend& backend);
void report_fpga_telemetry(
    OperatorLog& log, const ExecutorSpec& executor,
    const ExecutorPresentation& presentation, const SearchBackend& backend);
void report_gpu_policy_and_telemetry(
    OperatorLog& log, const ExecutorSpec& executor,
    const ExecutorPresentation& presentation, const SearchBackend& backend);
std::optional<BackendSelfTestReport> qualify_gpu_backend(
    const ExecutorSpec& executor, const SearchBackend& backend,
    const BackendSelfTestProgressCallback& progress_callback = {});

/* Exercise each configured executor without a campaign connection and emit
 * either human diagnostics or the requested structured report. */
bool run_offline_self_tests(
    OperatorLog& log, const std::vector<ExecutorSpec>& executors,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers, OfflineTestMode mode,
    std::optional<CpuImplementation> cpu_implementation);

}  // namespace keysearcher::worker

#endif
