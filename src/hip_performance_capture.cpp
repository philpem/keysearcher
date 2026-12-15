/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Offline AMD HIP performance evidence capture. Each selected device is
 * independently qualified, warmed up and sampled. Records are flushed as
 * they are produced so a later driver failure does not discard earlier data.
 */
#include "hip_performance_capture.hpp"

#include "backend_watchdog.hpp"
#include "delayed_progress.hpp"
#include "performance_log.hpp"
#include "worker_diagnostics.hpp"
#include "worker_format.hpp"

#include <fstream>
#include <locale>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace keysearcher::worker {
namespace {

void write_telemetry_sample(std::ostream& output, const std::string& prefix,
                            const SearchBackend& backend)
{
    try {
        const std::optional<GpuTelemetry> telemetry = backend.gpu_telemetry();
        write_performance_log_field(
            output, prefix + "available", telemetry ? UINT64_C(1) : UINT64_C(0));
        if (!telemetry) {
            return;
        }
        if (telemetry->temperature_celsius) {
            write_performance_log_field(
                output, prefix + "temperature_celsius",
                *telemetry->temperature_celsius);
        }
        if (telemetry->power_watts) {
            write_performance_log_field(
                output, prefix + "power_watts", *telemetry->power_watts);
        }
        if (telemetry->utilization_percent) {
            write_performance_log_field(
                output, prefix + "utilization_percent",
                *telemetry->utilization_percent);
        }
    } catch (const std::exception& error) {
        write_performance_log_field(
            output, prefix + "error", error.what());
    }
}

}  // namespace

bool capture_hip_performance(
    OperatorLog& log, const std::filesystem::path& output_path,
    const std::vector<ExecutorSpec>& executors,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers)
{
    constexpr unsigned kWarmupCount = 2U;
    constexpr unsigned kSampleCount = 20U;
    std::ofstream output(output_path, std::ios::out | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "open HIP performance log: " + output_path.string());
    }
    output.imbue(std::locale::classic());
    write_performance_log_field(
        output, "format", "keysearcher-hip-performance-v1");
    write_performance_log_field(output, "worker_version", kWorkerVersion);
    write_performance_log_field(output, "source_revision", kSourceRevision);
    write_performance_log_field(
        output, "warmup_count", static_cast<std::uint64_t>(kWarmupCount));
    write_performance_log_field(
        output, "sample_count", static_cast<std::uint64_t>(kSampleCount));

    bool passed = true;
    for (std::size_t device_index = 0U; device_index < executors.size();
         ++device_index) {
        const ExecutorSpec& executor = executors[device_index];
        const ExecutorPresentation presentation =
            describe_executor(executor, discovered_gpus);
        const std::string prefix =
            "device." + std::to_string(device_index) + ".";
        write_performance_log_field(
            output, prefix + "model", presentation.hardware_model);
        write_performance_log_field(
            output, prefix + "compute_major",
            static_cast<std::uint64_t>(presentation.compute_major));
        write_performance_log_field(
            output, prefix + "compute_minor",
            static_cast<std::uint64_t>(presentation.compute_minor));
        try {
            DelayedProgress progress(
                log, presentation.display_name, "HIP performance capture");
            BackendOperationWatchdog watchdog(
                log, presentation.display_name, "HIP performance capture");
            std::unique_ptr<SearchBackend> backend =
                make_backend(executor, gpu_providers);
            write_performance_log_field(
                output, prefix + "backend_kind", backend->kind());
            write_performance_log_field(
                output, prefix + "backend_version", backend->backend_version());
            write_performance_log_field(
                output, prefix + "configuration_fingerprint",
                backend->configuration_fingerprint());
            write_telemetry_sample(
                output, prefix + "telemetry.initial.", *backend);

            const BackendSelfTestReport smoke =
                run_backend_self_test(*backend);
            const std::optional<BackendSelfTestReport> randomized =
                qualify_gpu_backend(executor, *backend);
            if (!randomized) {
                throw std::runtime_error(
                    "HIP performance capture did not run randomized qualification");
            }
            write_performance_log_field(
                output, prefix + "correctness", "pass");
            write_performance_log_field(
                output, prefix + "smoke.positive_candidates_tested",
                smoke.positive.candidates_tested);
            write_performance_log_field(
                output, prefix + "randomized.positive_candidates_tested",
                randomized->positive.candidates_tested);

            unsigned completed_benchmarks = 0U;
            constexpr unsigned kTotalBenchmarks =
                kWarmupCount + kSampleCount;
            for (unsigned warmup = 0U; warmup < kWarmupCount; ++warmup) {
                const std::uint64_t rate = backend->benchmark();
                ++completed_benchmarks;
                watchdog.progress();
                progress.update(completed_benchmarks, kTotalBenchmarks);
                write_performance_log_field(
                    output,
                    prefix + "warmup." + std::to_string(warmup + 1U) +
                        ".candidates_per_second",
                    rate);
            }
            std::vector<std::uint64_t> rates;
            rates.reserve(kSampleCount);
            for (unsigned sample = 0U; sample < kSampleCount; ++sample) {
                const std::uint64_t rate = backend->benchmark();
                rates.push_back(rate);
                ++completed_benchmarks;
                watchdog.progress();
                progress.update(completed_benchmarks, kTotalBenchmarks);
                write_performance_log_field(
                    output,
                    prefix + "sample." + std::to_string(sample + 1U) +
                        ".candidates_per_second",
                    rate);
                write_telemetry_sample(
                    output,
                    prefix + "sample." + std::to_string(sample + 1U) +
                        ".telemetry.",
                    *backend);
            }
            const PerformanceSummary summary =
                summarize_performance_rates(rates);
            write_performance_log_field(
                output, prefix + "summary.minimum_candidates_per_second",
                summary.minimum);
            write_performance_log_field(
                output, prefix + "summary.median_candidates_per_second",
                summary.median);
            write_performance_log_field(
                output, prefix + "summary.mean_candidates_per_second",
                summary.mean);
            write_performance_log_field(
                output, prefix + "summary.maximum_candidates_per_second",
                summary.maximum);
            write_performance_log_field(
                output, prefix + "status", "pass");
            progress.complete();
            log.status(
                presentation.display_name,
                "HIP performance capture completed; median " +
                    format_count(summary.median) + " candidates/s.");
        } catch (const std::exception& error) {
            passed = false;
            write_performance_log_field(
                output, prefix + "status", "fail");
            write_performance_log_field(
                output, prefix + "error", error.what());
            log.error(presentation.display_name,
                      "HIP performance capture failed: " +
                          std::string(error.what()));
        }
    }
    write_performance_log_field(output, "status", passed ? "pass" : "fail");
    log.status("HIP performance log written to " + output_path.string());
    return passed;
}

}  // namespace keysearcher::worker
