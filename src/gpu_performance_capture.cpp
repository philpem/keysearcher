/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-neutral offline GPU performance evidence capture. Each device is
 * independently qualified, warmed up and sampled. Records are flushed as
 * they are produced so a later driver failure does not discard earlier data.
 */
#include "gpu_performance_capture.hpp"

#include "backend_watchdog.hpp"
#include "delayed_progress.hpp"
#include "field_diagnostics.hpp"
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

class QualificationProgress {
public:
    QualificationProgress(
        DelayedProgress& progress, BackendOperationWatchdog& watchdog,
        unsigned completed_before_phase, unsigned phase_vector_count,
        unsigned total_steps)
        : progress_(progress), watchdog_(watchdog),
          completed_before_phase_(completed_before_phase),
          phase_vector_count_(phase_vector_count), total_steps_(total_steps)
    {
    }

    void operator()(unsigned completed_vectors,
                    unsigned total_vectors) const
    {
        if (total_vectors != phase_vector_count_ ||
            completed_vectors > total_vectors) {
            throw std::logic_error(
                "GPU qualification reported an unexpected vector count");
        }
        watchdog_.progress();
        progress_.update(
            completed_before_phase_ + completed_vectors, total_steps_);
    }

private:
    DelayedProgress& progress_;
    BackendOperationWatchdog& watchdog_;
    unsigned completed_before_phase_;
    unsigned phase_vector_count_;
    unsigned total_steps_;
};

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
            output, prefix + "error",
            sanitize_field_diagnostic_text(error.what()));
    }
}

PerformanceSummary capture_variant(
    OperatorLog& log, std::ostream& output, const std::string& prefix,
    const ExecutorSpec& executor, const ExecutorPresentation& presentation,
    const GpuPerformanceVariant& variant,
    const GpuProviderRegistry& gpu_providers,
    unsigned warmup_count, unsigned sample_count)
{
    if (!executor.gpu_device) {
        throw std::logic_error(
            "GPU performance capture received a non-GPU executor");
    }
    const std::string context =
        presentation.display_name + " / " + variant.display_name;
    DelayedProgress progress(log, context, "GPU performance capture");
    BackendOperationWatchdog watchdog(
        log, context, "GPU performance capture");
    constexpr unsigned kSmokeVectorCount =
        kBackendSmokeSelfTestVectorCount;
    constexpr unsigned kRandomizedVectorCount =
        kBackendRandomizedSelfTestVectorCount;
    constexpr unsigned kQualificationSteps =
        kSmokeVectorCount + kRandomizedVectorCount;
    const unsigned total_steps =
        kQualificationSteps + warmup_count + sample_count;
    progress.update(0U, total_steps);
    std::unique_ptr<SearchBackend> backend =
        gpu_providers.make_performance_backend(
            *executor.gpu_device, variant.id);
    write_performance_log_field(
        output, prefix + "backend_kind", backend->kind());
    write_performance_log_field(
        output, prefix + "backend_version", backend->backend_version());
    write_performance_log_field(
        output, prefix + "configuration_fingerprint",
        backend->configuration_fingerprint());
    write_telemetry_sample(output, prefix + "telemetry.initial.", *backend);

    const QualificationProgress smoke_progress(
        progress, watchdog, 0U, kSmokeVectorCount, total_steps);
    const BackendSelfTestReport smoke =
        run_backend_self_test(*backend, smoke_progress);
    const QualificationProgress randomized_progress(
        progress, watchdog, kSmokeVectorCount, kRandomizedVectorCount,
        total_steps);
    const std::optional<BackendSelfTestReport> randomized =
        qualify_gpu_backend(executor, *backend, randomized_progress);
    if (!randomized) {
        throw std::runtime_error(
            "GPU performance variant did not run randomized qualification");
    }
    write_performance_log_field(output, prefix + "correctness", "pass");
    write_performance_log_field(
        output, prefix + "smoke.positive_candidates_tested",
        smoke.positive.candidates_tested);
    write_performance_log_field(
        output, prefix + "randomized.positive_candidates_tested",
        randomized->positive.candidates_tested);

    unsigned completed_benchmarks = 0U;
    for (unsigned warmup = 0U; warmup < warmup_count; ++warmup) {
        const std::uint64_t rate = backend->benchmark();
        ++completed_benchmarks;
        watchdog.progress();
        progress.update(
            kQualificationSteps + completed_benchmarks, total_steps);
        write_performance_log_field(
            output,
            prefix + "warmup." + std::to_string(warmup + 1U) +
                ".candidates_per_second",
            rate);
    }
    std::vector<std::uint64_t> rates;
    rates.reserve(sample_count);
    for (unsigned sample = 0U; sample < sample_count; ++sample) {
        const std::uint64_t rate = backend->benchmark();
        rates.push_back(rate);
        ++completed_benchmarks;
        watchdog.progress();
        progress.update(
            kQualificationSteps + completed_benchmarks, total_steps);
        const std::string sample_prefix =
            prefix + "sample." + std::to_string(sample + 1U) + ".";
        write_performance_log_field(
            output, sample_prefix + "candidates_per_second", rate);
        write_telemetry_sample(
            output, sample_prefix + "telemetry.", *backend);
    }
    const PerformanceSummary summary = summarize_performance_rates(rates);
    write_performance_log_field(
        output, prefix + "summary.minimum_candidates_per_second",
        summary.minimum);
    write_performance_log_field(
        output, prefix + "summary.median_candidates_per_second",
        summary.median);
    write_performance_log_field(
        output, prefix + "summary.mean_candidates_per_second", summary.mean);
    write_performance_log_field(
        output, prefix + "summary.maximum_candidates_per_second",
        summary.maximum);
    write_performance_log_field(output, prefix + "status", "pass");
    progress.complete();
    log.status(
        context, "GPU performance variant completed; median " +
                     format_count(summary.median) + " candidates/s.");
    return summary;
}

}  // namespace

bool capture_gpu_performance(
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
            "open GPU performance log: " + output_path.string());
    }
    output.imbue(std::locale::classic());
    write_performance_log_field(
        output, "format", "keysearcher-gpu-performance-v1");
    write_performance_log_field(output, "worker_version", kWorkerVersion);
    write_performance_log_field(output, "source_revision", kSourceRevision);
    write_performance_log_field(
        output, "warmup_count", static_cast<std::uint64_t>(kWarmupCount));
    write_performance_log_field(
        output, "sample_count", static_cast<std::uint64_t>(kSampleCount));

    bool production_passed = true;
    std::uint64_t experimental_failures = 0U;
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
        if (!executor.gpu_device) {
            throw std::logic_error(
                "GPU performance capture selected a non-GPU executor");
        }
        const std::string& provider_kind =
            executor.gpu_device->provider_name;
        write_performance_log_field(
            output, prefix + "provider_kind", provider_kind);
        write_performance_log_field(
            output, prefix + "device_class",
            diagnostic_device_class(
                provider_kind, presentation.compute_major,
                presentation.compute_minor));
        const gpu::ExecutionProfile profile =
            diagnostic_execution_profile(provider_kind);
        write_performance_log_field(
            output, prefix + "execution.maximum_work_records",
            profile.maximum_work_records);
        write_performance_log_field(
            output, prefix + "execution.maximum_candidates_per_launch",
            profile.maximum_candidates);

        const std::vector<GpuPerformanceVariant> variants =
            gpu_providers.performance_variants(*executor.gpu_device);
        write_performance_log_field(
            output, prefix + "variant_count",
            static_cast<std::uint64_t>(variants.size()));
        std::optional<std::uint64_t> production_median;
        std::optional<std::uint64_t> best_median;
        std::string best_variant_id;
        bool device_production_passed = true;
        for (std::size_t variant_index = 0U;
             variant_index < variants.size(); ++variant_index) {
            const GpuPerformanceVariant& variant = variants[variant_index];
            const std::string variant_prefix =
                prefix + "variant." + std::to_string(variant_index) + ".";
            write_performance_log_field(
                output, variant_prefix + "id", variant.id);
            write_performance_log_field(
                output, variant_prefix + "name", variant.display_name);
            write_performance_log_field(
                output, variant_prefix + "production",
                static_cast<std::uint64_t>(variant.production ? 1U : 0U));
            write_performance_log_field(
                output, variant_prefix + "work_group_size",
                static_cast<std::uint64_t>(variant.work_group_size));
            try {
                const PerformanceSummary summary = capture_variant(
                    log, output, variant_prefix, executor, presentation,
                    variant, gpu_providers, kWarmupCount, kSampleCount);
                if (variant.production) {
                    production_median = summary.median;
                }
                if (!best_median || summary.median > *best_median) {
                    best_median = summary.median;
                    best_variant_id = variant.id;
                }
            } catch (const std::exception& error) {
                write_performance_log_field(
                    output, variant_prefix + "correctness", "fail");
                write_performance_log_field(
                    output, variant_prefix + "status", "fail");
                write_performance_log_field(
                    output, variant_prefix + "error",
                    sanitize_field_diagnostic_text(error.what()));
                log.warning(
                    presentation.display_name + " / " + variant.display_name,
                    "GPU performance variant failed: " +
                        std::string(error.what()));
                if (variant.production) {
                    device_production_passed = false;
                } else {
                    ++experimental_failures;
                }
            }
        }
        if (best_median) {
            write_performance_log_field(
                output, prefix + "best_variant.id", best_variant_id);
            write_performance_log_field(
                output, prefix + "best_variant.median_candidates_per_second",
                *best_median);
        }
        if (best_median && production_median && *production_median != 0U) {
            const double improvement =
                (static_cast<double>(*best_median) /
                     static_cast<double>(*production_median) -
                 1.0) * 100.0;
            write_performance_log_field(
                output, prefix + "best_variant.improvement_percent",
                improvement);
        }
        write_performance_log_field(
            output, prefix + "status",
            device_production_passed ? "pass" : "fail");
        production_passed = production_passed && device_production_passed;
    }
    write_performance_log_field(
        output, "experimental_failure_count", experimental_failures);
    write_performance_log_field(
        output, "status", production_passed ? "pass" : "fail");
    log.status("GPU performance log written to " + output_path.string());
    return production_passed;
}

}  // namespace keysearcher::worker
