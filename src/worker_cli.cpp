/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Worker command-line parsing and validation. Defaults are resolved here so
 * every execution mode receives one internally consistent Options value.
 */
#include "worker_cli.hpp"

#include "platform.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace keysearcher::worker {
namespace {

constexpr std::string_view kDefaultServer =
    "https://keysearcher.philpem.me.uk";

void configure_qualification_selection(Options& options)
{
    if (options.backend_option_set) {
        throw std::invalid_argument(
            "--qualification-backend cannot be combined with --backend");
    }
    options.executor_selection.enable_cpu =
        options.qualification_backend == "cpu";
    options.executor_selection.enable_gpus =
        options.qualification_backend == "cuda" ||
        options.qualification_backend == "hip" ||
        options.qualification_backend == "sycl";
    options.executor_selection.enable_fpgas =
        options.qualification_backend == "fpga";
    options.executor_selection.require_cpu =
        options.executor_selection.enable_cpu;
    options.executor_selection.require_gpu =
        options.executor_selection.enable_gpus;
    if (options.executor_selection.enable_gpus) {
        options.executor_selection.gpu_provider_names = {
            options.qualification_backend};
    }
    if (options.executor_selection.enable_fpgas &&
        options.executor_selection.fpgas.empty()) {
        throw std::invalid_argument(
            "FPGA qualification requires at least one --fpga configuration");
    }
    if (!options.executor_selection.enable_fpgas &&
        !options.executor_selection.fpgas.empty()) {
        throw std::invalid_argument(
            "--fpga is valid only for FPGA qualification");
    }
    if (!options.executor_selection.enable_gpus &&
        options.gpu_option_mode == GpuOptionMode::enabled) {
        throw std::invalid_argument(
            "GPU selection options require CUDA, HIP or SYCL qualification");
    }
    if (options.executor_selection.enable_gpus &&
        options.gpu_option_mode == GpuOptionMode::disabled) {
        throw std::invalid_argument(
            "--no-gpus cannot be used for GPU qualification");
    }
    if (options.executor_selection.enable_cpu &&
        !options.qualification_cpu_implementation) {
        throw std::invalid_argument(
            "CPU qualification requires --qualification-cpu-implementation");
    }
    if (!options.executor_selection.enable_cpu &&
        options.qualification_cpu_implementation) {
        throw std::invalid_argument(
            "--qualification-cpu-implementation requires CPU qualification");
    }
    if (options.cpu_disabled_explicitly &&
        options.qualification_backend == "cpu") {
        throw std::invalid_argument(
            "CPU qualification cannot be combined with --no-cpu");
    }
}

void select_offline_test(Options& options, OfflineTestMode mode,
                         std::string_view option)
{
    if (options.offline_test != OfflineTestMode::none) {
        throw std::invalid_argument(
            "offline test modes cannot be combined: " + std::string(option));
    }
    options.offline_test = mode;
}

unsigned parse_cpu_thread_count(std::string_view value)
{
    unsigned count = 0;
    const std::from_chars_result parsed =
        std::from_chars(value.data(), value.data() + value.size(), count);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        count == 0U || count > keysearcher::kMaximumCpuThreads) {
        throw std::invalid_argument(
            "--cpu-threads must be an integer between 1 and 256; use "
            "--no-cpu to disable CPU execution");
    }
    return count;
}

unsigned parse_gpu_duty_cycle(std::string_view value)
{
    unsigned percent = 0U;
    const std::from_chars_result parsed =
        std::from_chars(value.data(), value.data() + value.size(), percent);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        percent < keysearcher::kMinimumGpuDutyCyclePercent ||
        percent > keysearcher::kMaximumGpuDutyCyclePercent) {
        throw std::invalid_argument(
            "--gpu-duty-cycle must be an integer between 5 and 100");
    }
    return percent;
}

std::uint64_t parse_cpu_minimum_rate(std::string_view value)
{
    std::uint64_t rate = 0U;
    const std::from_chars_result parsed =
        std::from_chars(value.data(), value.data() + value.size(), rate);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::invalid_argument(
            "--cpu-min-rate must be a non-negative integer");
    }
    return rate;
}

std::chrono::seconds parse_maximum_run_time(std::string_view value)
{
    std::uint64_t seconds = 0U;
    const std::from_chars_result parsed =
        std::from_chars(value.data(), value.data() + value.size(), seconds);
    constexpr std::uint64_t maximum_seconds =
        static_cast<std::uint64_t>(
            std::numeric_limits<std::chrono::seconds::rep>::max());
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        seconds == 0U || seconds > maximum_seconds) {
        throw std::invalid_argument(
            "--max-run-time must be a positive integer number of seconds");
    }
    return std::chrono::seconds(seconds);
}

bool option_requires_value(std::string_view argument)
{
    return argument == "--server" || argument == "--state" ||
           argument == "--state-dir" || argument == "--gpus" ||
           argument == "--gpu" || argument == "--fpga" ||
           argument == "--gpu-duty-cycle" ||
           argument == "--backend" || argument == "--cpu-threads" ||
           argument == "--cpu-priority" || argument == "--cpu-min-rate" ||
           argument == "--max-run-time" ||
           argument == "--qualification-backend" ||
           argument == "--qualification-cpu-implementation" ||
           argument == "--diagnostic-bundle" ||
           argument == "--gpu-performance-log" ||
           argument == "--gpu-benchmark" ||
           argument == "--hip-performance-log" ||
           argument == "--artifact-sha256";
}

}  // namespace

/* Parsing and validation intentionally happen in one pass followed by policy
 * checks. No execution mode needs to reinterpret raw command-line syntax. */
Options parse_options(int argc, char** argv)
{
    Options options;
    const keysearcher::platform::CpuTopology topology =
        keysearcher::platform::available_cpu_topology();
    options.cpu_threads = keysearcher::recommended_cpu_threads(
        topology.logical_processors, topology.physical_cores);
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (option_requires_value(argument)) {
            if (index + 1 >= argc) {
                throw std::invalid_argument(argument + " requires a value");
            }
            const std::string value = argv[++index];
            if (argument == "--server") {
                options.server = value;
            } else if (argument == "--state") {
                options.state_path = value;
            } else if (argument == "--state-dir") {
                options.state_directory = value;
            } else if (argument == "--backend") {
                options.backends = keysearcher::parse_backend_selection(value);
                options.backend_option_set = true;
            } else if (argument == "--qualification-backend") {
                if (value != "cpu" && value != "cuda" && value != "hip" &&
                    value != "sycl" && value != "fpga") {
                    throw std::invalid_argument(
                        "--qualification-backend accepts cpu, cuda, hip, sycl or fpga");
                }
                options.qualification_backend = value;
            } else if (argument == "--qualification-cpu-implementation") {
                if (value == "sse2") {
                    options.qualification_cpu_implementation =
                        keysearcher::CpuImplementation::sse2;
                } else if (value == "avx2") {
                    options.qualification_cpu_implementation =
                        keysearcher::CpuImplementation::avx2;
                } else {
                    throw std::invalid_argument(
                        "--qualification-cpu-implementation accepts sse2 or avx2");
                }
            } else if (argument == "--diagnostic-bundle") {
                options.diagnostic_bundle_path = value;
            } else if (argument == "--gpu-performance-log" ||
                       argument == "--hip-performance-log") {
                if (!options.gpu_performance_log_path.empty()) {
                    throw std::invalid_argument(
                        "GPU performance log option was specified more than once");
                }
                options.gpu_performance_log_path = value;
            } else if (argument == "--gpu-benchmark") {
                if (!options.gpu_benchmark_path.empty()) {
                    throw std::invalid_argument(
                        "GPU benchmark option was specified more than once");
                }
                options.gpu_benchmark_path = value;
            } else if (argument == "--artifact-sha256") {
                options.artifact_sha256 = value;
            } else if (argument == "--gpus") {
                if (value != "auto") {
                    throw std::invalid_argument("--gpus accepts only auto");
                }
                if (options.gpu_option_mode == GpuOptionMode::disabled) {
                    throw std::invalid_argument(
                        "--gpus cannot be combined with --no-gpus");
                }
                options.executor_selection.enable_gpus = true;
                options.gpu_option_mode = GpuOptionMode::enabled;
            } else if (argument == "--gpu") {
                if (options.gpu_option_mode == GpuOptionMode::disabled) {
                    throw std::invalid_argument(
                        "--gpu cannot be combined with --no-gpus");
                }
                options.executor_selection.gpu_ids.push_back(value);
                options.executor_selection.enable_gpus = true;
                options.executor_selection.require_gpu = true;
                options.gpu_option_mode = GpuOptionMode::enabled;
            } else if (argument == "--gpu-duty-cycle") {
                if (options.gpu_option_mode == GpuOptionMode::disabled) {
                    throw std::invalid_argument(
                        "--gpu-duty-cycle cannot be combined with --no-gpus");
                }
                options.executor_selection.gpu_duty_cycle_percent =
                    parse_gpu_duty_cycle(value);
                options.executor_selection.enable_gpus = true;
                options.gpu_option_mode = GpuOptionMode::enabled;
            } else if (argument == "--fpga") {
                options.executor_selection.fpgas.push_back(
                    keysearcher::parse_fpga_configuration(value));
            } else if (argument == "--cpu-threads") {
                options.cpu_threads = parse_cpu_thread_count(value);
                options.cpu_options_set = true;
            } else if (argument == "--cpu-min-rate") {
                options.executor_selection.minimum_cpu_rate =
                    parse_cpu_minimum_rate(value);
                options.cpu_options_set = true;
            } else if (argument == "--max-run-time") {
                if (options.maximum_run_time) {
                    throw std::invalid_argument(
                        "--max-run-time was specified more than once");
                }
                options.maximum_run_time = parse_maximum_run_time(value);
            } else {
                if (value != "normal" && value != "idle") {
                    throw std::invalid_argument(
                        "--cpu-priority must be normal or idle");
                }
                options.cpu_idle_priority = value == "idle";
                options.cpu_options_set = true;
            }
        } else if (argument == "--register-only") {
            options.register_only = true;
        } else if (argument == "--once") {
            options.once = true;
        } else if (argument == "--no-gpus") {
            if (options.gpu_option_mode == GpuOptionMode::enabled) {
                throw std::invalid_argument(
                    "--no-gpus cannot be combined with GPU selection options");
            }
            options.executor_selection.enable_gpus = false;
            options.gpu_option_mode = GpuOptionMode::disabled;
        } else if (argument == "--no-cpu") {
            options.executor_selection.enable_cpu = false;
            options.executor_selection.require_cpu = false;
            options.cpu_disabled_explicitly = true;
        } else if (argument == "--require-gpu") {
            if (options.gpu_option_mode == GpuOptionMode::disabled) {
                throw std::invalid_argument(
                    "--require-gpu cannot be combined with --no-gpus");
            }
            options.executor_selection.require_gpu = true;
            options.gpu_option_mode = GpuOptionMode::enabled;
        } else if (argument == "--list-devices") {
            options.list_devices = true;
        } else if (argument == "--self-test") {
            select_offline_test(options, OfflineTestMode::human, argument);
        } else if (argument == "--self-test-json") {
            select_offline_test(options, OfflineTestMode::json, argument);
        } else if (argument == "--qualification-test-json") {
            select_offline_test(
                options, OfflineTestMode::conformance_json, argument);
        } else {
            throw std::invalid_argument("unknown or incomplete argument: " + argument);
        }
    }
    const bool has_state_file = !options.state_path.empty();
    const bool has_state_directory = !options.state_directory.empty();
    const bool diagnostic_mode = !options.diagnostic_bundle_path.empty();
    const bool gpu_performance_mode =
        !options.gpu_performance_log_path.empty();
    const bool gpu_benchmark_mode = !options.gpu_benchmark_path.empty();
    const bool gpu_capture_mode =
        gpu_performance_mode || gpu_benchmark_mode;
    if (has_state_file && has_state_directory) {
        throw std::invalid_argument(
            "--state and --state-dir cannot be combined; choose one state location");
    }
    if (gpu_performance_mode && gpu_benchmark_mode) {
        throw std::invalid_argument(
            "--gpu-performance-log and --gpu-benchmark cannot be combined");
    }
    if (diagnostic_mode && gpu_capture_mode) {
        throw std::invalid_argument(
            "--diagnostic-bundle cannot be combined with GPU performance "
            "capture or benchmark options");
    }
    if (diagnostic_mode) {
        if (options.artifact_sha256.empty()) {
            throw std::invalid_argument(
                "--diagnostic-bundle requires --artifact-sha256");
        }
        if (!options.server.empty() || has_state_file || options.register_only ||
            options.once ||
            options.list_devices || options.offline_test != OfflineTestMode::none ||
            options.backend_option_set || options.cpu_options_set ||
            !options.executor_selection.fpgas.empty() ||
            !options.qualification_backend.empty() ||
            options.qualification_cpu_implementation) {
            throw std::invalid_argument(
                "--diagnostic-bundle is an offline GPU mode and cannot be "
                "combined with campaign, CPU, FPGA, qualification or listing options");
        }
        if (options.gpu_option_mode == GpuOptionMode::disabled) {
            throw std::invalid_argument(
                "--diagnostic-bundle cannot be combined with --no-gpus");
        }
        options.executor_selection.enable_cpu = false;
        options.executor_selection.enable_gpus = true;
        options.executor_selection.enable_fpgas = false;
        options.executor_selection.require_gpu = false;
    } else if (!options.artifact_sha256.empty()) {
        throw std::invalid_argument(
            "--artifact-sha256 requires --diagnostic-bundle");
    }
    if (gpu_capture_mode) {
        const char* option_name = gpu_performance_mode
            ? "--gpu-performance-log"
            : "--gpu-benchmark";
        if (!options.server.empty() || has_state_file || has_state_directory ||
            options.register_only || options.once || options.list_devices ||
            options.offline_test != OfflineTestMode::none ||
            options.backend_option_set || options.cpu_options_set ||
            !options.executor_selection.fpgas.empty() ||
            !options.qualification_backend.empty() ||
            options.qualification_cpu_implementation) {
            throw std::invalid_argument(
                std::string(option_name) +
                " is an offline GPU mode and cannot be combined with campaign, "
                "CPU, FPGA, qualification or listing options");
        }
        if (options.gpu_option_mode == GpuOptionMode::disabled) {
            throw std::invalid_argument(
                std::string(option_name) +
                " cannot be combined with --no-gpus");
        }
        if (options.executor_selection.gpu_duty_cycle_percent != 100U) {
            throw std::invalid_argument(
                std::string(option_name) +
                " requires a 100% GPU duty cycle");
        }
        options.executor_selection.enable_cpu = false;
        options.executor_selection.enable_gpus = true;
        options.executor_selection.enable_fpgas = false;
        options.executor_selection.require_gpu = true;
    }
    if (options.offline_test != OfflineTestMode::none &&
        (!options.server.empty() || has_state_file || has_state_directory ||
         options.register_only || options.once || options.list_devices)) {
        throw std::invalid_argument(
            "--self-test is an offline mode and cannot be combined with "
            "--server, --state, --state-dir, --register-only, --once or "
            "--list-devices");
    }
    if (options.register_only && options.once) {
        throw std::invalid_argument(
            "--once cannot be combined with --register-only");
    }
    if (options.list_devices && options.once) {
        throw std::invalid_argument(
            "--once cannot be combined with --list-devices");
    }
    if (options.offline_test == OfflineTestMode::conformance_json &&
        options.qualification_backend.empty()) {
        throw std::invalid_argument(
            "--qualification-test-json requires --qualification-backend");
    }
    if (options.offline_test != OfflineTestMode::conformance_json &&
        !options.qualification_backend.empty()) {
        throw std::invalid_argument(
            "--qualification-backend requires --qualification-test-json");
    }
    if (has_state_file && keysearcher::platform::requires_private_state_directory()) {
        throw std::invalid_argument(
            "this platform requires --state-dir so SQLite sidecars inherit "
            "private access controls");
    }
    if (options.backend_option_set &&
        options.gpu_option_mode == GpuOptionMode::enabled) {
        throw std::invalid_argument(
            "--backend cannot be combined with --gpus, --gpu or --require-gpu; "
            "select GPU backends in the --backend list");
    }
    if (options.offline_test == OfflineTestMode::conformance_json) {
        configure_qualification_selection(options);
    }
    if (options.backend_option_set) {
        const bool has_cpu =
            std::find(options.backends.begin(), options.backends.end(),
                      keysearcher::BackendKind::cpu) != options.backends.end();
        const bool has_cuda =
            std::find(options.backends.begin(), options.backends.end(),
                      keysearcher::BackendKind::gpu) != options.backends.end();
        const bool has_fpga =
            std::find(options.backends.begin(), options.backends.end(),
                      keysearcher::BackendKind::fpga) != options.backends.end();
        if (has_cuda && options.gpu_option_mode == GpuOptionMode::disabled) {
            throw std::invalid_argument(
                "--backend includes cuda but --no-gpus disables GPU execution");
        }
        if (has_cpu && options.cpu_disabled_explicitly) {
            throw std::invalid_argument(
                "--backend includes cpu but --no-cpu disables CPU execution");
        }
        options.executor_selection.enable_cpu = has_cpu;
        options.executor_selection.require_cpu = has_cpu;
        options.executor_selection.enable_gpus = has_cuda;
        options.executor_selection.enable_fpgas = has_fpga;
        options.executor_selection.require_gpu = has_cuda;
        if (has_cuda) {
            options.executor_selection.gpu_provider_names.push_back("cuda");
        }
        if (has_fpga && options.executor_selection.fpgas.empty()) {
            throw std::invalid_argument(
                "--backend fpga requires at least one --fpga configuration");
        }
        if (!has_fpga && !options.executor_selection.fpgas.empty()) {
            throw std::invalid_argument(
                "--fpga was configured but the backend list excludes fpga");
        }
    } else if (has_state_file &&
               options.gpu_option_mode == GpuOptionMode::unspecified) {
        // Preserve the original single-file default as CPU-only. Automatic
        // multi-device discovery requires the independently recoverable state
        // files provided by --state-dir.
        options.executor_selection.enable_gpus = false;
        options.executor_selection.require_cpu =
            options.executor_selection.enable_cpu;
    }
    if (!options.executor_selection.enable_cpu && options.cpu_options_set) {
        if (options.cpu_disabled_explicitly) {
            throw std::invalid_argument(
                "CPU configuration options cannot be combined with --no-cpu");
        }
        throw std::invalid_argument(
            "CPU configuration options require the CPU backend");
    }
    if (options.executor_selection.enable_cpu && options.cpu_options_set) {
        options.executor_selection.require_cpu = true;
    }
    const bool campaign_mode = !options.list_devices &&
                               options.offline_test == OfflineTestMode::none &&
                               !diagnostic_mode && !gpu_capture_mode;
    if (options.maximum_run_time &&
        (!campaign_mode || options.register_only)) {
        throw std::invalid_argument(
            "--max-run-time is valid only when processing campaign work");
    }
    if (campaign_mode) {
        if (options.server.empty()) {
            options.server = kDefaultServer;
        }
        if (!has_state_file && !has_state_directory) {
            options.state_directory =
                keysearcher::platform::default_state_directory();
        }
    }
    return options;
}

// Information commands write only to standard output and never initialize a
// backend, state database or GPU runtime.
void print_help(std::ostream& output)
{
    output <<
        "Usage: keysearcher_worker [OPTIONS]\n"
        "\n"
        "Join the public key-search campaign. With no options, Keysearcher uses\n"
        "every compatible GPU it discovers, or an idle-priority CPU executor\n"
        "when no GPU is available.\n"
        "\n"
        "Common options:\n"
        "  --help                         Show this help and exit\n"
        "  --version                      Show the version and exit\n"
        "  --server URL                   Control-plane server\n"
        "  --state-dir DIRECTORY          Private node and executor state\n"
        "  --state FILE                   Legacy single-executor state file\n"
        "  --once                         Process at most one work response\n"
        "  --max-run-time SECONDS         Stop leasing, then drain active work\n"
        "  --register-only                Register without requesting work\n"
        "\n"
        "Executor selection:\n"
        "  --backend cpu,cuda,fpga        Explicit legacy backend selection\n"
        "  --no-cpu                       Disable the CPU executor\n"
        "  --no-gpus                      Disable GPU discovery\n"
        "  --gpus auto                    Use every compatible GPU\n"
        "  --gpu STABLE-ID                Require one named GPU; repeatable\n"
        "  --require-gpu                  Fail if no selected GPU is available\n"
        "  --gpu-duty-cycle PERCENT       Maximum average GPU activity (5..100)\n"
        "  --fpga NAME=uart:/DEVICE[,max-tiles=N]\n"
        "                                 Add a named FPGA executor\n"
        "  --cpu-threads N                Require CPU; thread count (1..256)\n"
        "  --cpu-priority idle|normal     Require CPU; scheduling priority\n"
        "  --cpu-min-rate N               Require CPU; minimum aggregate rate\n"
        "  --list-devices                 List discovered devices and exit\n"
        "\n"
        "Diagnostics:\n"
        "  --self-test                    Run human-readable offline tests\n"
        "  --self-test-json               Emit offline test JSON\n"
        "  --gpu-performance-log FILE     Qualify and benchmark GPU variants\n"
        "  --gpu-benchmark FILE           Quickly benchmark without qualification\n"
        "\n"
        "See https://github.com/philpem/keysearcher for advanced qualification\n"
        "and field-diagnostic options.\n";
}

bool handle_information_request(int argc, char** argv)
{
    if (argc != 2) {
        return false;
    }
    const std::string_view argument = argv[1];
    if (argument == "--help") {
        print_help(std::cout);
        return true;
    }
    if (argument == "--version") {
        std::cout << "Keysearcher " << kWorkerVersion << '\n';
        return true;
    }
    return false;
}


}  // namespace keysearcher::worker
