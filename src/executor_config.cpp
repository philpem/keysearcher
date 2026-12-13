/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Resolve the current command-line backend selection into explicit executor
 * instances. Instance naming is authoritative here because it determines which
 * durable state database is reopened after a restart.
 */
#include "executor_config.hpp"

#include <algorithm>
#include <stdexcept>

namespace keysearcher {

std::string_view backend_kind_name(BackendKind kind)
{
    switch (kind) {
    case BackendKind::cpu:
        return "cpu";
    case BackendKind::cuda:
        return "cuda";
    }
    throw std::invalid_argument("executor backend kind is invalid");
}

std::vector<BackendKind> parse_backend_selection(std::string_view value)
{
    std::vector<BackendKind> selected;
    std::size_t first = 0;
    while (first <= value.size()) {
        const std::size_t comma = value.find(',', first);
        const std::size_t end = comma == std::string_view::npos ? value.size() : comma;
        const std::string_view name = value.substr(first, end - first);
        BackendKind kind;
        if (name == "cpu") {
            kind = BackendKind::cpu;
        } else if (name == "cuda") {
            kind = BackendKind::cuda;
        } else {
            throw std::invalid_argument("backend list accepts cpu and cuda");
        }
        if (std::find(selected.begin(), selected.end(), kind) != selected.end()) {
            throw std::invalid_argument("backend list contains a duplicate: " +
                                        std::string(name));
        }
        selected.push_back(kind);
        if (comma == std::string_view::npos) {
            break;
        }
        first = comma + 1U;
    }
    return selected;
}

std::vector<ExecutorSpec> resolve_executor_specs(
    const std::vector<BackendKind>& selected_backends, unsigned cpu_threads,
    bool cpu_idle_priority)
{
    if (selected_backends.empty()) {
        throw std::invalid_argument("at least one executor backend is required");
    }
    if (cpu_threads == 0U || cpu_threads > kMaximumCpuThreads) {
        throw std::invalid_argument(
            "CPU executor thread count must be between 1 and 256");
    }
    std::vector<ExecutorSpec> executors;
    executors.reserve(selected_backends.size());
    for (const BackendKind kind : selected_backends) {
        const std::string name(backend_kind_name(kind));
        for (const ExecutorSpec& existing : executors) {
            if (existing.instance_name == name) {
                throw std::invalid_argument(
                    "executor instance name is duplicated: " + name);
            }
        }
        const bool is_cpu = kind == BackendKind::cpu;
        executors.push_back(ExecutorSpec{
            name,
            kind,
            is_cpu ? cpu_threads : 0U,
            is_cpu && cpu_idle_priority,
        });
    }
    return executors;
}

}  // namespace keysearcher
