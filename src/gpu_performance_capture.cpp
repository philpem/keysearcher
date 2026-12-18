/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-neutral offline GPU performance capture. Normal evidence capture
 * qualifies each variant independently; quick optimization benchmarks skip
 * qualification. Both modes benchmark in a balanced interleaved order so
 * temperature and clock drift do not systematically favour one variant.
 * Records are flushed as produced so a later driver failure preserves the
 * results already gathered.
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
#include <utility>
#include <vector>

namespace keysearcher::worker {
namespace {

struct CapturePolicy {
    const char* mode;
    unsigned warmup_count;
    unsigned sample_count;
    bool qualify_variants;
};

constexpr CapturePolicy kQualificationPolicy{
    "qualification", 2U, 20U, true};
constexpr CapturePolicy kBenchmarkPolicy{
    "benchmark", 1U, 5U, false};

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

    void operator()(unsigned completed_vectors, unsigned total_vectors) const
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

struct VariantCapture {
    VariantCapture(GpuPerformanceVariant description_value,
                   std::string prefix_value, std::string context_value)
        : description(std::move(description_value)),
          prefix(std::move(prefix_value)), context(std::move(context_value))
    {
    }

    GpuPerformanceVariant description;
    std::string prefix;
    std::string context;
    std::unique_ptr<GpuPerformanceBackend> backend;
    std::vector<GpuPerformanceSample> samples;
    bool passed = false;
};

void write_telemetry(std::ostream& output, const std::string& prefix,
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

template <typename Value>
void write_optional_integer(std::ostream& output, const std::string& key,
                            const std::optional<Value>& value)
{
    if (value) {
        write_performance_log_field(
            output, key, static_cast<std::uint64_t>(*value));
    }
}

void write_resources(std::ostream& output, const std::string& prefix,
                     const GpuPerformanceVariant::Resources& resources)
{
    const bool available = resources.architecture ||
        resources.runtime_version || resources.driver_version ||
        resources.compute_unit_count || resources.wavefront_size ||
        resources.registers_per_work_item ||
        resources.private_memory_bytes_per_work_item ||
        resources.static_shared_memory_bytes_per_work_group ||
        resources.dynamic_shared_memory_bytes_per_work_group ||
        resources.maximum_threads_per_work_group ||
        resources.maximum_active_work_groups_per_compute_unit ||
        resources.benchmark_candidates || resources.benchmark_work_records ||
        resources.benchmark_launches;
    write_performance_log_field(
        output, prefix + "resources.available",
        static_cast<std::uint64_t>(available ? 1U : 0U));
    if (resources.architecture) {
        write_performance_log_field(
            output, prefix + "resources.architecture", *resources.architecture);
    }
    write_optional_integer(output, prefix + "resources.runtime_version",
                           resources.runtime_version);
    write_optional_integer(output, prefix + "resources.driver_version",
                           resources.driver_version);
    write_optional_integer(output, prefix + "resources.compute_unit_count",
                           resources.compute_unit_count);
    write_optional_integer(output, prefix + "resources.wavefront_size",
                           resources.wavefront_size);
    write_optional_integer(output, prefix + "resources.registers_per_work_item",
                           resources.registers_per_work_item);
    write_optional_integer(
        output, prefix + "resources.private_memory_bytes_per_work_item",
        resources.private_memory_bytes_per_work_item);
    write_optional_integer(
        output, prefix + "resources.static_shared_memory_bytes_per_work_group",
        resources.static_shared_memory_bytes_per_work_group);
    write_optional_integer(
        output, prefix + "resources.dynamic_shared_memory_bytes_per_work_group",
        resources.dynamic_shared_memory_bytes_per_work_group);
    write_optional_integer(
        output, prefix + "resources.maximum_threads_per_work_group",
        resources.maximum_threads_per_work_group);
    write_optional_integer(
        output,
        prefix + "resources.maximum_active_work_groups_per_compute_unit",
        resources.maximum_active_work_groups_per_compute_unit);
    write_optional_integer(output, prefix + "workload.candidates",
                           resources.benchmark_candidates);
    write_optional_integer(output, prefix + "workload.work_records",
                           resources.benchmark_work_records);
    write_optional_integer(output, prefix + "workload.launches",
                           resources.benchmark_launches);
}

void write_sample(std::ostream& output, const std::string& prefix,
                  const GpuPerformanceSample& sample)
{
    write_performance_log_field(
        output, prefix + "candidates_per_second",
        sample.candidates_per_second);
    write_optional_integer(output, prefix + "candidates_tested",
                           sample.candidates_tested);
    write_optional_integer(output, prefix + "wall_time_nanoseconds",
                           sample.wall_time_nanoseconds);
    write_optional_integer(output, prefix + "device_time_nanoseconds",
                           sample.device_time_nanoseconds);
    write_optional_integer(output, prefix + "launch_count", sample.launch_count);
}

void write_identity(std::ostream& output, const VariantCapture& capture)
{
    write_performance_log_field(
        output, capture.prefix + "id", capture.description.id);
    write_performance_log_field(
        output, capture.prefix + "name", capture.description.display_name);
    write_performance_log_field(
        output, capture.prefix + "production",
        static_cast<std::uint64_t>(capture.description.production ? 1U : 0U));
    write_performance_log_field(
        output, capture.prefix + "work_group_size",
        static_cast<std::uint64_t>(capture.description.work_group_size));
    write_resources(output, capture.prefix, capture.description.resources);
}

void create_variant_backend(std::ostream& output,
                            const ExecutorSpec& executor,
                            const GpuProviderRegistry& providers,
                            VariantCapture& capture)
{
    capture.backend = providers.make_performance_backend(
        *executor.gpu_device, capture.description.id);
    write_performance_log_field(
        output, capture.prefix + "backend_kind", capture.backend->kind());
    write_performance_log_field(
        output, capture.prefix + "backend_version",
        capture.backend->backend_version());
    write_performance_log_field(
        output, capture.prefix + "configuration_fingerprint",
        capture.backend->configuration_fingerprint());
    write_telemetry(output, capture.prefix + "telemetry.initial.",
                    *capture.backend);
}

void qualify_variant(OperatorLog& log, std::ostream& output,
                     const ExecutorSpec& executor, VariantCapture& capture)
{
    constexpr unsigned kSmokeVectors = kBackendSmokeSelfTestVectorCount;
    constexpr unsigned kRandomizedVectors =
        kBackendRandomizedSelfTestVectorCount;
    constexpr unsigned kTotalVectors = kSmokeVectors + kRandomizedVectors;
    DelayedProgress progress(
        log, capture.context, "GPU performance qualification");
    BackendOperationWatchdog watchdog(
        log, capture.context, "GPU performance qualification");
    progress.update(0U, kTotalVectors);

    const QualificationProgress smoke_progress(
        progress, watchdog, 0U, kSmokeVectors, kTotalVectors);
    const BackendSelfTestReport smoke =
        run_backend_self_test(*capture.backend, smoke_progress);
    const QualificationProgress randomized_progress(
        progress, watchdog, kSmokeVectors, kRandomizedVectors, kTotalVectors);
    const std::optional<BackendSelfTestReport> randomized =
        qualify_gpu_backend(executor, *capture.backend, randomized_progress);
    if (!randomized) {
        throw std::runtime_error(
            "GPU performance variant did not run randomized qualification");
    }
    write_performance_log_field(
        output, capture.prefix + "correctness", "pass");
    write_performance_log_field(
        output, capture.prefix + "smoke.positive_candidates_tested",
        smoke.positive.candidates_tested);
    write_performance_log_field(
        output, capture.prefix + "randomized.positive_candidates_tested",
        randomized->positive.candidates_tested);
    progress.complete();
}

void fail_variant(OperatorLog& log, std::ostream& output,
                  VariantCapture& capture, const std::exception& error)
{
    capture.backend.reset();
    capture.passed = false;
    write_performance_log_field(output, capture.prefix + "status", "fail");
    write_performance_log_field(
        output, capture.prefix + "error",
        sanitize_field_diagnostic_text(error.what()));
    log.warning(capture.context,
                "GPU performance variant failed: " + std::string(error.what()));
}

void run_rounds(OperatorLog& log, std::ostream& output,
                const std::string& device_context,
                std::vector<VariantCapture>& captures, unsigned round_count,
                bool warmup)
{
    const std::string phase = warmup ? "warmup" : "sample";
    const std::uint64_t total =
        static_cast<std::uint64_t>(captures.size()) * round_count;
    DelayedProgress progress(log, device_context, "GPU performance " + phase);
    BackendOperationWatchdog watchdog(
        log, device_context, "GPU performance " + phase);
    progress.update(0U, total);
    std::uint64_t completed = 0U;
    for (unsigned round = 0U; round < round_count; ++round) {
        const std::vector<std::size_t> order =
            balanced_performance_order(captures.size(), round);
        for (std::size_t position = 0U; position < order.size(); ++position) {
            const std::size_t index = order[position];
            VariantCapture& capture = captures[index];
            if (capture.backend) {
                try {
                    const GpuPerformanceSample sample =
                        capture.backend->capture_performance_sample();
                    const std::string sample_prefix = capture.prefix + phase +
                        "." + std::to_string(round + 1U) + ".";
                    write_performance_log_field(
                        output, sample_prefix + "execution_position",
                        static_cast<std::uint64_t>(position + 1U));
                    write_sample(output, sample_prefix, sample);
                    write_telemetry(output, sample_prefix + "telemetry.",
                                    *capture.backend);
                    if (!warmup) {
                        capture.samples.push_back(sample);
                    }
                } catch (const std::exception& error) {
                    fail_variant(log, output, capture, error);
                }
            }
            watchdog.progress();
            progress.update(++completed, total);
        }
    }
    progress.complete();
}

std::vector<double> paired_improvements(
    const VariantCapture& production, const VariantCapture& experiment)
{
    if (production.samples.empty() ||
        production.samples.size() != experiment.samples.size()) {
        return {};
    }
    std::vector<double> improvements;
    improvements.reserve(production.samples.size());
    for (std::size_t index = 0U; index < production.samples.size(); ++index) {
        const std::uint64_t baseline =
            production.samples[index].candidates_per_second;
        if (baseline == 0U) {
            throw std::runtime_error(
                "production performance sample reported a zero rate");
        }
        const double ratio =
            static_cast<double>(
                experiment.samples[index].candidates_per_second) /
            static_cast<double>(baseline);
        improvements.push_back((ratio - 1.0) * 100.0);
    }
    return improvements;
}

void write_summary(std::ostream& output, VariantCapture& capture)
{
    std::vector<std::uint64_t> rates;
    rates.reserve(capture.samples.size());
    for (const GpuPerformanceSample& sample : capture.samples) {
        rates.push_back(sample.candidates_per_second);
    }
    const PerformanceSummary summary = summarize_performance_rates(rates);
    write_performance_log_field(
        output, capture.prefix + "summary.minimum_candidates_per_second",
        summary.minimum);
    write_performance_log_field(
        output, capture.prefix + "summary.median_candidates_per_second",
        summary.median);
    write_performance_log_field(
        output, capture.prefix + "summary.mean_candidates_per_second",
        summary.mean);
    write_performance_log_field(
        output, capture.prefix + "summary.maximum_candidates_per_second",
        summary.maximum);
    capture.passed = true;
    write_performance_log_field(output, capture.prefix + "status", "pass");
}

double write_comparison(std::ostream& output, VariantCapture& capture,
                        const VariantCapture& production)
{
    const std::vector<double> improvements =
        paired_improvements(production, capture);
    if (improvements.empty()) {
        throw std::runtime_error("paired performance samples are incomplete");
    }
    for (std::size_t index = 0U; index < improvements.size(); ++index) {
        write_performance_log_field(
            output,
            capture.prefix + "comparison.production.sample." +
                std::to_string(index + 1U) + ".improvement_percent",
            improvements[index]);
    }
    const PerformanceComparisonSummary summary =
        summarize_performance_comparisons(improvements);
    const std::string prefix = capture.prefix + "comparison.production.";
    write_performance_log_field(output, prefix + "minimum_improvement_percent",
                                summary.minimum_percent);
    write_performance_log_field(output, prefix + "median_improvement_percent",
                                summary.median_percent);
    write_performance_log_field(output, prefix + "mean_improvement_percent",
                                summary.mean_percent);
    write_performance_log_field(output, prefix + "maximum_improvement_percent",
                                summary.maximum_percent);
    write_performance_log_field(output, prefix + "standard_deviation_percent",
                                summary.standard_deviation_percent);
    return summary.median_percent;
}

bool capture_device(OperatorLog& log, std::ostream& output,
                    const std::string& prefix, const ExecutorSpec& executor,
                    const ExecutorPresentation& presentation,
                    const GpuProviderRegistry& providers,
                    const CapturePolicy& policy,
                    std::uint64_t& experimental_failures)
{
    if (!executor.gpu_device) {
        throw std::logic_error(
            "GPU performance capture selected a non-GPU executor");
    }
    const std::vector<GpuPerformanceVariant> variants =
        providers.performance_variants(*executor.gpu_device);
    if (variants.empty()) {
        throw std::runtime_error("GPU provider exposed no performance variants");
    }
    write_performance_log_field(output, prefix + "variant_count",
                                static_cast<std::uint64_t>(variants.size()));
    std::vector<VariantCapture> captures;
    captures.reserve(variants.size());
    for (std::size_t index = 0U; index < variants.size(); ++index) {
        captures.emplace_back(
            variants[index], prefix + "variant." + std::to_string(index) + ".",
            presentation.display_name + " / " + variants[index].display_name);
        write_identity(output, captures.back());
    }

    VariantCapture* production = nullptr;
    for (VariantCapture& capture : captures) {
        if (capture.description.production) {
            if (production != nullptr) {
                throw std::runtime_error(
                    "GPU provider exposed multiple production variants");
            }
            production = &capture;
        }
        try {
            create_variant_backend(output, executor, providers, capture);
            if (policy.qualify_variants) {
                qualify_variant(log, output, executor, capture);
            } else {
                write_performance_log_field(
                    output, capture.prefix + "qualification", "skipped");
            }
        } catch (const std::exception& error) {
            if (policy.qualify_variants) {
                write_performance_log_field(
                    output, capture.prefix + "correctness", "fail");
            }
            fail_variant(log, output, capture, error);
        }
    }
    if (production == nullptr) {
        throw std::runtime_error(
            "GPU provider exposed no production performance variant");
    }

    run_rounds(log, output, presentation.display_name, captures,
               policy.warmup_count, true);
    run_rounds(log, output, presentation.display_name, captures,
               policy.sample_count, false);

    for (VariantCapture& capture : captures) {
        if (!capture.backend) {
            if (!capture.description.production) {
                ++experimental_failures;
            }
            continue;
        }
        try {
            write_summary(output, capture);
        } catch (const std::exception& error) {
            fail_variant(log, output, capture, error);
            if (!capture.description.production) {
                ++experimental_failures;
            }
        }
    }

    if (production->passed) {
        std::string best_variant_id = production->description.id;
        double best_improvement = 0.0;
        for (VariantCapture& capture : captures) {
            if (!capture.passed) {
                continue;
            }
            const double median = write_comparison(output, capture, *production);
            if (median > best_improvement) {
                best_improvement = median;
                best_variant_id = capture.description.id;
            }
        }
        write_performance_log_field(
            output, prefix + "best_variant.id", best_variant_id);
        write_performance_log_field(
            output, prefix + "best_variant.paired_median_improvement_percent",
            best_improvement);
    }
    write_performance_log_field(output, prefix + "status",
                                production->passed ? "pass" : "fail");
    return production->passed;
}

bool capture_gpu_performance_with_policy(
    OperatorLog& log, const std::filesystem::path& output_path,
    const std::vector<ExecutorSpec>& executors,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers, const CapturePolicy& policy)
{
    std::ofstream output(output_path, std::ios::out | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "open GPU performance log: " + output_path.string());
    }
    output.imbue(std::locale::classic());
    write_performance_log_field(output, "format",
                                "keysearcher-gpu-performance-v2");
    write_performance_log_field(output, "worker_version", kWorkerVersion);
    write_performance_log_field(output, "source_revision", kSourceRevision);
    write_performance_log_field(output, "mode", policy.mode);
    write_performance_log_field(output, "warmup_count",
                                static_cast<std::uint64_t>(policy.warmup_count));
    write_performance_log_field(output, "sample_count",
                                static_cast<std::uint64_t>(policy.sample_count));
    write_performance_log_field(output, "sample_order", "balanced-interleaved");

    bool production_passed = true;
    std::uint64_t experimental_failures = 0U;
    for (std::size_t device_index = 0U; device_index < executors.size();
         ++device_index) {
        const ExecutorSpec& executor = executors[device_index];
        const ExecutorPresentation presentation =
            describe_executor(executor, discovered_gpus);
        const std::string prefix =
            "device." + std::to_string(device_index) + ".";
        write_performance_log_field(output, prefix + "model",
                                    presentation.hardware_model);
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
        const std::string& provider_kind = executor.gpu_device->provider_name;
        write_performance_log_field(output, prefix + "provider_kind",
                                    provider_kind);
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
        production_passed = capture_device(
            log, output, prefix, executor, presentation, gpu_providers,
            policy, experimental_failures) && production_passed;
    }
    write_performance_log_field(output, "experimental_failure_count",
                                experimental_failures);
    write_performance_log_field(output, "status",
                                production_passed ? "pass" : "fail");
    log.status("GPU performance log written to " + output_path.string());
    return production_passed;
}

}  // namespace

bool capture_gpu_performance(
    OperatorLog& log, const std::filesystem::path& output_path,
    const std::vector<ExecutorSpec>& executors,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers)
{
    return capture_gpu_performance_with_policy(
        log, output_path, executors, discovered_gpus, gpu_providers,
        kQualificationPolicy);
}

bool capture_gpu_benchmark(
    OperatorLog& log, const std::filesystem::path& output_path,
    const std::vector<ExecutorSpec>& executors,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers)
{
    return capture_gpu_performance_with_policy(
        log, output_path, executors, discovered_gpus, gpu_providers,
        kBenchmarkPolicy);
}

}  // namespace keysearcher::worker
