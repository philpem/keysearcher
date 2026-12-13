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

#include <string>
#include <string_view>
#include <vector>

namespace keysearcher {

inline constexpr unsigned kMaximumCpuThreads = 256U;

enum class BackendKind {
    cpu,
    cuda,
};

std::string_view backend_kind_name(BackendKind kind);

struct ExecutorSpec {
    // Stable local name used in state filenames and operator diagnostics.
    std::string instance_name;
    BackendKind backend_kind;
    // CPU-only settings are zero/false for non-CPU executor instances.
    unsigned cpu_threads;
    bool cpu_idle_priority;
};

std::vector<BackendKind> parse_backend_selection(std::string_view value);

std::vector<ExecutorSpec> resolve_executor_specs(
    const std::vector<BackendKind>& selected_backends, unsigned cpu_threads,
    bool cpu_idle_priority);

}  // namespace keysearcher

#endif
