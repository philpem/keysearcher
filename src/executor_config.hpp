/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Worker executor configuration independent of network and compute code. CLI
 * backend selections are resolved into stable executor instances so discovery
 * can later produce multiple devices without teaching orchestration about
 * provider-specific naming or configuration.
 */
#ifndef KEYSEARCHER_EXECUTOR_CONFIG_HPP
#define KEYSEARCHER_EXECUTOR_CONFIG_HPP

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher {

inline constexpr unsigned kMaximumCpuThreads = 256U;

enum class BackendKind {
    cpu,
    cuda,
    fpga,
};

std::string_view backend_kind_name(BackendKind kind);

struct ConfiguredFpga {
    // Operator-controlled stable name used in the executor state filename.
    std::string name;
    std::string transport;
    std::string endpoint;
};

struct ExecutorSpec {
    // Stable local name used in state filenames and operator diagnostics.
    std::string instance_name;
    BackendKind backend_kind;
    // CPU-only settings are zero/false for non-CPU executor instances.
    unsigned cpu_threads;
    bool cpu_idle_priority;
    // Provider-local ordinal selected only after matching a stable device ID.
    std::optional<unsigned> device_index;
    // Present only for explicitly configured FPGA executor instances.
    std::optional<ConfiguredFpga> fpga;
};

struct DiscoveredGpu {
    BackendKind backend_kind;
    unsigned device_index;
    std::string stable_id;
    std::string display_name;
};

struct ExecutorSelection {
    bool enable_cpu = true;
    bool enable_gpus = true;
    bool enable_fpgas = true;
    bool require_gpu = false;
    std::vector<std::string> gpu_ids;
    std::vector<ConfiguredFpga> fpgas;
};

std::vector<BackendKind> parse_backend_selection(std::string_view value);
ConfiguredFpga parse_fpga_configuration(std::string_view value);

std::vector<ExecutorSpec> resolve_executor_specs(
    const ExecutorSelection& selection,
    const std::vector<DiscoveredGpu>& discovered_gpus, unsigned cpu_threads,
    bool cpu_idle_priority);

}  // namespace keysearcher

#endif
