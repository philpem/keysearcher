/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Backend runtime and diagnostic modes for the worker executable. Backend
 * ownership stays local to each operation; the immutable provider registry is
 * owned by the application and outlives all calls into this module.
 */
#include "worker_diagnostics.hpp"

#include <keysearcher/fpga_backend.hpp>
#ifdef KEYSEARCHER_HAVE_CUDA_BACKEND
#include <keysearcher/cuda_backend.hpp>
#endif
#ifdef KEYSEARCHER_HAVE_METAL_BACKEND
#include <keysearcher/metal_backend.hpp>
#endif

#include "backend_watchdog.hpp"
#include "delayed_progress.hpp"
#include "platform.hpp"
#include "self_test_report.hpp"
#include "worker_format.hpp"

#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace keysearcher::worker {
namespace {

bool model_character(char character)
{
    return (character >= 'A' && character <= 'Z') ||
           (character >= 'a' && character <= 'z') ||
           (character >= '0' && character <= '9') || character == '.' ||
           character == '_' || character == '+' || character == '(' ||
           character == ')' || character == '@' || character == '/' ||
           character == '-';
}

bool model_initial(char character)
{
    return (character >= 'A' && character <= 'Z') ||
           (character >= 'a' && character <= 'z') ||
           (character >= '0' && character <= '9');
}

std::string public_hardware_model(std::string_view value,
                                  std::string_view fallback)
{
    constexpr std::size_t kMaximumLength = 80U;
    std::string model;
    model.reserve(std::min(value.size(), kMaximumLength));
    bool pending_space = false;
    for (const char character : value) {
        if (model_character(character)) {
            if (pending_space && !model.empty() &&
                model.size() + 1U < kMaximumLength) {
                model.push_back(' ');
            }
            pending_space = false;
            if (model.size() == kMaximumLength) {
                break;
            }
            model.push_back(character);
        } else {
            pending_space = true;
        }
    }
    if (model.empty() || !model_initial(model.front())) {
        return std::string(fallback);
    }
    return model;
}

keysearcher::cmd05::Key random_self_test_key()
{
    /* Pair sums of 255 select the unique maximum-size fibre shape. Four random
     * bytes retain an unpredictable target while guaranteeing that accelerator
     * backends cross their bounded-launch paths during every startup test. */
    std::array<std::uint8_t, 4> random_bytes{};
    keysearcher::platform::secure_random(random_bytes.data(),
                                         random_bytes.size());
    return keysearcher::make_maximum_fibre_challenge(random_bytes);
}

class SelfTestProgressObserver {
public:
    SelfTestProgressObserver(keysearcher::DelayedProgress& progress,
                             BackendOperationWatchdog& watchdog,
                             unsigned completed_before_phase,
                             unsigned phase_steps, unsigned total_steps)
        : progress_(progress), watchdog_(watchdog),
          completed_before_phase_(completed_before_phase),
          phase_steps_(phase_steps), total_steps_(total_steps)
    {
    }

    void operator()(unsigned completed, unsigned phase_steps) const
    {
        if (phase_steps != phase_steps_ || completed > phase_steps_) {
            throw std::logic_error(
                "backend self-test reported invalid vector progress");
        }
        watchdog_.progress();
        progress_.update(completed_before_phase_ + completed, total_steps_);
    }

private:
    keysearcher::DelayedProgress& progress_;
    BackendOperationWatchdog& watchdog_;
    unsigned completed_before_phase_;
    unsigned phase_steps_;
    unsigned total_steps_;
};

}  // namespace

std::uint64_t benchmark_backend(keysearcher::OperatorLog& log,
                                std::string_view context,
                                const keysearcher::SearchBackend& backend,
                                std::string_view display_name)
{
    keysearcher::DelayedProgress progress(
        log, std::string(context),
        "Benchmarking " + std::string(display_name));
    BackendOperationWatchdog watchdog(
        log, std::string(context),
        "Benchmarking " + std::string(display_name));
    const std::uint64_t rate = backend.benchmark();
    progress.complete();
    return rate;
}

keysearcher::GpuProviderRegistry discover_gpu_providers()
{
    std::vector<keysearcher::BuiltinGpuProvider> builtin_providers;
#ifdef KEYSEARCHER_HAVE_CUDA_BACKEND
    builtin_providers.push_back(keysearcher::BuiltinGpuProvider{
        "cuda",
        keysearcher::GpuProviderInstance{
            keysearcher::builtin_cuda_provider(), std::nullopt, {}},
    });
#endif
#ifdef KEYSEARCHER_HAVE_METAL_BACKEND
    builtin_providers.push_back(keysearcher::BuiltinGpuProvider{
        "metal",
        keysearcher::GpuProviderInstance{
            keysearcher::builtin_metal_provider(),
            keysearcher::builtin_metal_performance_provider(), {}},
    });
#endif
#ifdef KEYSEARCHER_HAVE_DYNAMIC_GPU_PROVIDERS
    return keysearcher::GpuProviderRegistry::discover_installed_allowlisted(
        std::move(builtin_providers));
#else
    return keysearcher::GpuProviderRegistry::from_builtin(
        std::move(builtin_providers));
#endif
}

std::unique_ptr<keysearcher::SearchBackend> make_backend(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::GpuProviderRegistry& gpu_providers,
    std::optional<keysearcher::CpuImplementation> cpu_implementation)
{
    if (executor.backend_kind == keysearcher::BackendKind::cpu) {
        if (cpu_implementation) {
            return keysearcher::make_cpu_backend_for_qualification(
                executor.cpu_threads, *cpu_implementation,
                executor.cpu_idle_priority);
        }
        return keysearcher::make_cpu_backend(
            executor.cpu_threads, executor.cpu_idle_priority);
    }
#ifdef KEYSEARCHER_HAVE_FPGA_BACKEND
    if (executor.backend_kind == keysearcher::BackendKind::fpga) {
        if (!executor.fpga || executor.fpga->transport != "uart") {
            throw std::runtime_error("FPGA executor has no UART configuration");
        }
        return keysearcher::make_fpga_uart_backend(
            executor.fpga->name, executor.fpga->endpoint,
            executor.fpga->maximum_active_tiles);
    }
#endif
    if (executor.backend_kind == keysearcher::BackendKind::gpu) {
        if (!executor.gpu_device) {
            throw std::runtime_error("GPU executor has no selected device");
        }
        return gpu_providers.make_backend(
            *executor.gpu_device, executor.gpu_duty_cycle_percent);
    }
    throw std::runtime_error("selected backend is not present in this worker build");
}

ExecutorPresentation describe_executor(
    const keysearcher::ExecutorSpec& executor,
    const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus)
{
    if (executor.backend_kind == keysearcher::BackendKind::cpu) {
        return ExecutorPresentation{
            "cpu", "Host CPU",
            public_hardware_model(keysearcher::platform::cpu_model_name(),
                                  "Host CPU")};
    }
    if (executor.backend_kind == keysearcher::BackendKind::fpga) {
        if (!executor.fpga) {
            throw std::runtime_error("FPGA executor has no device description");
        }
        return ExecutorPresentation{
            executor.instance_name,
            executor.fpga->transport + ':' + executor.fpga->endpoint,
            "FPGA accelerator"};
    }
    if (!executor.gpu_device) {
        throw std::runtime_error("GPU executor has no selected device");
    }
    for (const keysearcher::DiscoveredGpu& device : discovered_gpus) {
        if (device.reference == *executor.gpu_device) {
            return ExecutorPresentation{
                device.stable_id, device.display_name,
                public_hardware_model(device.display_name, "GPU accelerator"),
                device.compute_major, device.compute_minor};
        }
    }
    throw std::runtime_error("selected GPU is absent from discovery results");
}

std::string self_test_summary(
    std::string_view stable_id,
    const keysearcher::SearchBackend& backend,
    const keysearcher::BackendSelfTestReport& report)
{
    const keysearcher::BackendSelfTestVectorReport& positive = report.positive;
    const keysearcher::BackendSelfTestVectorReport& negative = report.negative;
    std::ostringstream output;
    output << "Startup diagnostics passed";
    if (stable_id != "cpu") {
        output << " for device " << stable_id;
    }
    output << ": found the known key ("
           << format_count(positive.candidates_found) << " of "
           << format_count(positive.candidates_tested)
           << " candidates) and correctly rejected the absent key ("
           << format_count(negative.candidates_found) << " of "
           << format_count(negative.candidates_tested)
           << " candidates matched). Backend implementation: "
           << backend.backend_version() << '.';
    return output.str();
}

std::string randomized_self_test_summary(
    const keysearcher::BackendSelfTestReport& report)
{
    std::ostringstream output;
    output << "Randomized maximum-workload diagnostic passed: found the known "
              "key ("
           << format_count(report.positive.candidates_found) << " of "
           << format_count(report.positive.candidates_tested)
           << " candidates) and correctly rejected the absent key ("
           << format_count(report.negative.candidates_found) << " of "
           << format_count(report.negative.candidates_tested)
           << " candidates matched).";
    return output.str();
}

void report_startup_diagnostic(
    keysearcher::OperatorLog& log,
    const keysearcher::ExecutorSpec& executor,
    const ExecutorPresentation& presentation)
{
    std::ostringstream message;
    message << "Checking backend";
    if (executor.backend_kind == keysearcher::BackendKind::cpu) {
        message << " with " << executor.cpu_threads << " thread"
                << (executor.cpu_threads == 1U ? "" : "s") << " at "
                << (executor.cpu_idle_priority ? "idle" : "normal")
                << " priority";
    }
    message << "...";
    log.status(presentation.display_name, message.str());
}

void report_gpu_policy_and_telemetry(
    keysearcher::OperatorLog& log,
    const keysearcher::ExecutorSpec& executor,
    const ExecutorPresentation& presentation,
    const keysearcher::SearchBackend& backend)
{
    if (executor.backend_kind != keysearcher::BackendKind::gpu) {
        return;
    }
    log.status(presentation.display_name,
               "GPU duty-cycle limit: " +
                   std::to_string(executor.gpu_duty_cycle_percent) +
                   "% (pacing occurs between completed device batches).");
    try {
        const std::optional<keysearcher::GpuTelemetry> telemetry =
            backend.gpu_telemetry();
        if (!telemetry) {
            log.status(presentation.display_name,
                       "GPU telemetry is unavailable from this driver/device.");
            return;
        }
        log.status(presentation.display_name,
                   "GPU telemetry: " + format_gpu_telemetry(*telemetry) + ".");
    } catch (const std::exception& error) {
        log.warning(presentation.display_name,
                    "Could not read GPU telemetry: " +
                        std::string(error.what()));
    }
}

namespace {

std::string fpga_telemetry_status(std::uint8_t status)
{
    std::vector<std::string_view> names;
    if ((status & keysearcher::kFpgaTelemetrySampleValid) != 0U) {
        names.push_back("valid");
    }
    if ((status & keysearcher::kFpgaTelemetryJtagBusy) != 0U) {
        names.push_back("jtag-busy");
    }
    if ((status & keysearcher::kFpgaTelemetryJtagLocked) != 0U) {
        names.push_back("jtag-locked");
    }
    if ((status & keysearcher::kFpgaTelemetryJtagModified) != 0U) {
        names.push_back("jtag-modified");
    }
    if ((status & keysearcher::kFpgaTelemetryDrpTimeout) != 0U) {
        names.push_back("drp-timeout");
    }
    std::ostringstream output;
    for (std::size_t index = 0U; index < names.size(); ++index) {
        if (index != 0U) {
            output << ',';
        }
        output << names[index];
    }
    const std::uint8_t unknown = static_cast<std::uint8_t>(
        status & ~keysearcher::kFpgaTelemetryKnownStatus);
    if (unknown != 0U) {
        if (!names.empty()) {
            output << ',';
        }
        output << "unknown-0x" << std::hex << static_cast<unsigned>(unknown);
    }
    const std::string description = output.str();
    return description.empty() ? "not-yet-sampled" : description;
}

}  // namespace

void report_fpga_capabilities(
    keysearcher::OperatorLog& log,
    const keysearcher::ExecutorSpec& executor,
    const ExecutorPresentation& presentation,
    const keysearcher::SearchBackend& backend)
{
#ifdef KEYSEARCHER_HAVE_FPGA_BACKEND
    if (executor.backend_kind != keysearcher::BackendKind::fpga) {
        return;
    }
    const auto* fpga = dynamic_cast<const keysearcher::FpgaBackend*>(&backend);
    if (fpga == nullptr) {
        log.warning(presentation.display_name,
                    "FPGA backend does not expose its capability interface.");
        return;
    }

    const keysearcher::FpgaCapabilities capabilities = fpga->capabilities();
    std::ostringstream output;
    output << "FPGA image: protocol v"
           << static_cast<unsigned>(capabilities.protocol_version)
           << ", build 0x" << std::hex << std::uppercase << std::setfill('0')
           << std::setw(8) << capabilities.build_id << ", features 0x"
           << std::setw(8) << capabilities.features << "; geometry "
           << std::dec
           << static_cast<unsigned>(capabilities.physical_tile_count)
           << " tiles, " << capabilities.lane_count
           << " lanes; active-tile limit " << capabilities.active_tile_limit
           << "; clocks " << capabilities.slow_clock_hz << '/'
           << capabilities.fast_clock_hz << " Hz.";
    log.status(presentation.display_name, output.str());

    for (unsigned bit = 0U; bit < 32U; ++bit) {
        const std::uint32_t mask = std::uint32_t{1U} << bit;
        if ((capabilities.features & mask) == 0U) {
            continue;
        }
        std::ostringstream feature_output;
        feature_output << "  feature bit " << bit << " (0x" << std::hex
                       << std::uppercase << std::setfill('0') << std::setw(8)
                       << mask << "): ";
        if ((mask & keysearcher::kFpgaKnownFeatures) != 0U) {
            feature_output << keysearcher::describe_fpga_features(mask);
        } else {
            feature_output << "unknown/reserved";
        }
        log.status(presentation.display_name, feature_output.str());
    }
#else
    static_cast<void>(log);
    static_cast<void>(executor);
    static_cast<void>(presentation);
    static_cast<void>(backend);
#endif
}

void report_fpga_telemetry(
    keysearcher::OperatorLog& log,
    const keysearcher::ExecutorSpec& executor,
    const ExecutorPresentation& presentation,
    const keysearcher::SearchBackend& backend)
{
    if (executor.backend_kind != keysearcher::BackendKind::fpga) {
        return;
    }
    const auto* fpga = dynamic_cast<const keysearcher::FpgaBackend*>(&backend);
    if (fpga == nullptr) {
        log.warning(presentation.display_name,
                    "FPGA backend does not expose its telemetry interface.");
        return;
    }
    try {
        const std::optional<keysearcher::FpgaTelemetry> telemetry =
            fpga->telemetry();
        if (!telemetry) {
            log.status(presentation.display_name,
                       "FPGA telemetry has not produced a sample yet.");
            return;
        }
        std::ostringstream output;
        output << "FPGA telemetry sample " << telemetry->sample_counter << ": "
               << std::fixed << std::setprecision(2)
               << telemetry->temperature_celsius << " C, "
               << std::setprecision(3)
               << "VCCINT " << telemetry->vccint_volts << " V, VCCAUX "
               << telemetry->vccaux_volts << " V; status "
               << fpga_telemetry_status(telemetry->status)
               << " (raw status 0x" << std::hex << std::setfill('0')
               << std::setw(2) << static_cast<unsigned>(telemetry->status)
               << ", temperature 0x" << std::setw(4)
               << telemetry->temperature_raw << ", VCCINT 0x" << std::setw(4)
               << telemetry->vccint_raw << ", VCCAUX 0x" << std::setw(4)
               << telemetry->vccaux_raw << ").";
        log.status(presentation.display_name, output.str());
    } catch (const std::exception& error) {
        log.warning(presentation.display_name,
                    "FPGA telemetry unavailable: " +
                        std::string(error.what()));
    }
}

std::optional<keysearcher::BackendSelfTestReport> qualify_gpu_backend(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::SearchBackend& backend,
    const keysearcher::BackendSelfTestProgressCallback& progress_callback)
{
    if (executor.backend_kind != keysearcher::BackendKind::gpu) {
        return std::nullopt;
    }
    return keysearcher::run_backend_randomized_self_test(
        backend, random_self_test_key(), progress_callback);
}

namespace {

keysearcher::OfflineSelfTestExecutorReport failed_self_test_report(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::SearchBackend* backend)
{
    if (backend != nullptr) {
        return keysearcher::OfflineSelfTestExecutorReport{
            std::string(backend->kind()),
            std::string(backend->backend_version()),
            std::string(backend->configuration_fingerprint()), std::nullopt,
            std::nullopt, std::nullopt,
            "backend self-test failed; see standard error"};
    }
    return keysearcher::OfflineSelfTestExecutorReport{
        std::string(keysearcher::backend_kind_name(executor.backend_kind)),
        "unavailable", "unavailable", std::nullopt, std::nullopt,
        std::nullopt, "backend self-test failed; see standard error"};
}

}  // namespace

bool run_offline_self_tests(
    keysearcher::OperatorLog& log,
    const std::vector<keysearcher::ExecutorSpec>& executors,
    const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus,
    const keysearcher::GpuProviderRegistry& gpu_providers,
    OfflineTestMode mode,
    std::optional<keysearcher::CpuImplementation> cpu_implementation)
{
    const bool json_output = mode != OfflineTestMode::human;
    const bool conformance_test = mode == OfflineTestMode::conformance_json;
    bool passed = true;
    std::vector<keysearcher::OfflineSelfTestExecutorReport> structured_reports;
    structured_reports.reserve(executors.size());
    for (const keysearcher::ExecutorSpec& executor : executors) {
        const ExecutorPresentation presentation =
            describe_executor(executor, discovered_gpus);
        std::unique_ptr<keysearcher::SearchBackend> backend;
        try {
            BackendOperationWatchdog watchdog(
                log, presentation.display_name, "Offline backend diagnostics");
            std::optional<keysearcher::DelayedProgress> diagnostic_progress;
            keysearcher::BackendSelfTestProgressCallback smoke_progress;
            keysearcher::BackendSelfTestProgressCallback randomized_progress;
            if (!json_output) {
                report_startup_diagnostic(log, executor, presentation);
                const unsigned total_steps =
                    keysearcher::kBackendSmokeSelfTestVectorCount +
                    (executor.backend_kind == keysearcher::BackendKind::gpu
                         ? keysearcher::kBackendRandomizedSelfTestVectorCount
                         : 0U);
                diagnostic_progress.emplace(
                    log, presentation.display_name, "Startup diagnostics");
                smoke_progress = SelfTestProgressObserver(
                    *diagnostic_progress, watchdog, 0U,
                    keysearcher::kBackendSmokeSelfTestVectorCount,
                    total_steps);
                randomized_progress = SelfTestProgressObserver(
                    *diagnostic_progress, watchdog,
                    keysearcher::kBackendSmokeSelfTestVectorCount,
                    keysearcher::kBackendRandomizedSelfTestVectorCount,
                    total_steps);
            }
            backend = make_backend(
                executor, gpu_providers, cpu_implementation);
            if (!json_output) {
                report_fpga_capabilities(
                    log, executor, presentation, *backend);
                report_fpga_telemetry(log, executor, presentation, *backend);
                report_gpu_policy_and_telemetry(
                    log, executor, presentation, *backend);
            }
            std::optional<keysearcher::BackendSelfTestReport> report;
            std::optional<keysearcher::BackendSelfTestReport>
                randomized_report;
            std::optional<keysearcher::BackendConformanceTestReport>
                conformance_report;
            if (conformance_test) {
                conformance_report = keysearcher::run_backend_conformance_test(
                    *backend, random_self_test_key());
            } else {
                report = keysearcher::run_backend_self_test(
                    *backend, smoke_progress);
                randomized_report = qualify_gpu_backend(
                    executor, *backend, randomized_progress);
                if (diagnostic_progress) {
                    diagnostic_progress->complete();
                }
            }
            structured_reports.push_back(
                keysearcher::OfflineSelfTestExecutorReport{
                    std::string(backend->kind()),
                    std::string(backend->backend_version()),
                    std::string(backend->configuration_fingerprint()), report,
                    randomized_report, conformance_report, std::nullopt});
            if (!json_output) {
                log.status(presentation.display_name,
                           self_test_summary(presentation.stable_id, *backend,
                                             *report));
                if (randomized_report) {
                    log.status(
                        presentation.display_name,
                        randomized_self_test_summary(*randomized_report));
                }
            }
        } catch (const std::exception& error) {
            passed = false;
            structured_reports.push_back(
                failed_self_test_report(executor, backend.get()));
            std::ostringstream message;
            message << "Startup diagnostics failed";
            if (backend) {
                message << " for backend " << backend->backend_version();
            }
            message << ": " << error.what();
            log.error(presentation.display_name, message.str());
        }
    }
    if (json_output) {
        std::cout << keysearcher::serialize_self_test_report(
                         kWorkerVersion, structured_reports)
                  << '\n';
    }
    return passed;
}

}  // namespace keysearcher::worker
