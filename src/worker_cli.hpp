/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Command-line contract for the worker executable. This module owns option
 * syntax, cross-option validation, defaults and the information-only commands.
 * Parsed options describe policy; execution and resource ownership remain in
 * the application and campaign modules.
 */
#ifndef KEYSEARCHER_WORKER_CLI_HPP
#define KEYSEARCHER_WORKER_CLI_HPP

#include <keysearcher/cpu_search.hpp>

#include "executor_config.hpp"

#include <chrono>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher::worker {

inline constexpr std::string_view kWorkerVersion = KEYSEARCHER_VERSION;
inline constexpr std::string_view kSourceRevision = KEYSEARCHER_SOURCE_REVISION;

enum class GpuOptionMode {
    unspecified,
    enabled,
    disabled,
};

enum class OfflineTestMode {
    none,
    human,
    json,
    conformance_json,
};

struct Options {
    std::string server;
    std::filesystem::path state_path;
    std::filesystem::path state_directory;
    std::vector<BackendKind> backends{BackendKind::cpu};
    ExecutorSelection executor_selection;
    unsigned cpu_threads = 1U;
    bool cpu_idle_priority = true;
    bool cpu_options_set = false;
    // Preserve explicit disable intent for order-independent conflict checks.
    bool cpu_disabled_explicitly = false;
    bool backend_option_set = false;
    GpuOptionMode gpu_option_mode = GpuOptionMode::unspecified;
    bool list_devices = false;
    OfflineTestMode offline_test = OfflineTestMode::none;
    std::string qualification_backend;
    std::optional<CpuImplementation> qualification_cpu_implementation;
    bool register_only = false;
    bool once = false;
    std::optional<std::chrono::seconds> maximum_run_time;
    std::filesystem::path diagnostic_bundle_path;
    std::filesystem::path gpu_performance_log_path;
    std::filesystem::path gpu_benchmark_path;
    std::string artifact_sha256;
};

/* Parse arguments and resolve defaults into one validated policy value. Invalid
 * syntax or incompatible modes are reported with std::invalid_argument. */
Options parse_options(int argc, char** argv);
void print_help(std::ostream& output);
/* Handle --help or --version only when it is the sole argument. */
bool handle_information_request(int argc, char** argv);

}  // namespace keysearcher::worker

#endif
