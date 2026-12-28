/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Entry point for the CMD05 worker. It reports build identity, parses options,
 * discovers requested devices and dispatches listing, diagnostic or campaign
 * modes. Submodules own transport, persistence and executor lifetimes so this
 * file remains focused on process-level orchestration and exit status.
 */
#include "campaign_runner.hpp"
#include "executor_config.hpp"
#include "field_diagnostic_runner.hpp"
#include "gpu_provider_registry.hpp"
#include "gpu_performance_capture.hpp"
#include "operator_log.hpp"
#include "worker_cli.hpp"
#include "worker_diagnostics.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using keysearcher::worker::OfflineTestMode;
using keysearcher::worker::Options;
using keysearcher::worker::capture_gpu_benchmark;
using keysearcher::worker::capture_gpu_performance;
using keysearcher::worker::discover_gpu_providers;
using keysearcher::worker::run_field_diagnostics;
using keysearcher::worker::run_offline_self_tests;

std::string gpu_discovery_message(std::string_view detail)
{
    if (detail.find("CUDA driver version is insufficient") !=
        std::string_view::npos) {
        return "CUDA is installed, but the NVIDIA driver is too old for this "
               "Keysearcher build. Update the driver or use CPU-only mode; "
               "continuing without CUDA devices. Details: " +
               std::string(detail);
    }
    return "An optional GPU provider could not be used; continuing discovery "
           "with the remaining devices. Details: " + std::string(detail);
}

}  // namespace

int main(int argc, char** argv)
{
    if (keysearcher::worker::handle_information_request(argc, argv)) {
        return EXIT_SUCCESS;
    }
    keysearcher::OperatorLog log(std::cerr);
    // Standard error keeps the startup identity visible without corrupting
    // JSON reports and other machine-readable standard-output modes.
    log.status("Keysearcher " +
               std::string(keysearcher::worker::kWorkerVersion) +
               " -- <https://github.com/philpem/keysearcher>"
               " -- <https://keysearcher.philpem.me.uk>");
    log.status("(C) 2026 Phil Pemberton <philpem@philpem.me.uk>. GPLv3.");
    try {
        const Options options = keysearcher::worker::parse_options(argc, argv);
        /* Explicit CPU/FPGA-only campaign runs must not initialise unrelated
         * GPU runtimes. Device listing and GPU diagnostics still discover all
         * providers because discovery is the purpose of those modes. */
        const bool discover_gpus = options.executor_selection.enable_gpus ||
                                   options.list_devices ||
                                   !options.diagnostic_bundle_path.empty();
        keysearcher::GpuProviderRegistry gpu_providers = discover_gpus
            ? discover_gpu_providers()
            : keysearcher::GpuProviderRegistry::from_builtin({});
        for (const std::string& warning : gpu_providers.warnings()) {
            log.warning("GPU discovery: " + gpu_discovery_message(warning));
        }
        const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus =
            gpu_providers.devices();
        if (options.list_devices) {
            std::cout << "ID\tPROVIDER\tDEVICE\n"
                      << "cpu\tcpu\tHost CPU\n";
            for (const keysearcher::DiscoveredGpu& device : discovered_gpus) {
                std::cout << device.stable_id << '\t'
                          << device.reference.provider_name
                          << '\t' << device.display_name << '\n';
            }
            for (const keysearcher::ConfiguredFpga& fpga :
                 options.executor_selection.fpgas) {
                std::cout << "fpga-" << fpga.name << "\tfpga\t"
                          << fpga.transport << ':' << fpga.endpoint;
                if (fpga.maximum_active_tiles) {
                    std::cout << ",max-tiles="
                              << *fpga.maximum_active_tiles;
                }
                std::cout << '\n';
            }
            return EXIT_SUCCESS;
        }
        if (!options.diagnostic_bundle_path.empty()) {
            return run_field_diagnostics(
                       log, options, discovered_gpus, gpu_providers)
                       ? EXIT_SUCCESS
                       : EXIT_FAILURE;
        }
        const std::vector<keysearcher::ExecutorSpec> executor_specs =
            keysearcher::resolve_executor_specs(
                options.executor_selection, discovered_gpus, options.cpu_threads,
                options.cpu_idle_priority);
        if (!options.gpu_performance_log_path.empty()) {
            return capture_gpu_performance(
                       log, options.gpu_performance_log_path, executor_specs,
                       discovered_gpus, gpu_providers)
                       ? EXIT_SUCCESS
                       : EXIT_FAILURE;
        }
        if (!options.gpu_benchmark_path.empty()) {
            return capture_gpu_benchmark(
                       log, options.gpu_benchmark_path, executor_specs,
                       discovered_gpus, gpu_providers)
                       ? EXIT_SUCCESS
                       : EXIT_FAILURE;
        }
        if (options.offline_test != OfflineTestMode::none) {
            return run_offline_self_tests(
                       log, executor_specs, discovered_gpus, gpu_providers,
                       options.offline_test,
                       options.qualification_cpu_implementation)
                       ? EXIT_SUCCESS
                       : EXIT_FAILURE;
        }
        return keysearcher::worker::run_campaign(
                   log, options, executor_specs, discovered_gpus,
                   gpu_providers)
                   ? EXIT_SUCCESS
                   : EXIT_FAILURE;
    } catch (const std::exception& error) {
        log.error(error.what());
        return EXIT_FAILURE;
    }
}
