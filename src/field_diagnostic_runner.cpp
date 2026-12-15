/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Execution and classification of offline GPU field diagnostics.
 */
#include "field_diagnostic_runner.hpp"

#include <keysearcher/backend_self_test.hpp>

#include "backend_watchdog.hpp"
#include "delayed_progress.hpp"
#include "field_diagnostics.hpp"
#include "node_state.hpp"
#include "platform.hpp"
#include "worker_diagnostics.hpp"
#include "worker_identity.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace keysearcher::worker {
namespace {

struct DiagnosticAttempt {
    std::string backend_version = "unavailable";
    std::string configuration_fingerprint = "unavailable";
    std::optional<keysearcher::BackendConformanceTestReport> report;
    std::string failed_stage;
    std::vector<std::string> errors;
    std::uint64_t duration_ms = 0U;
};

void append_exception_chain(const std::exception& error,
                            std::vector<std::string>& chain)
{
    chain.push_back(error.what());
    try {
        std::rethrow_if_nested(error);
    } catch (const std::exception& nested) {
        append_exception_chain(nested, chain);
    } catch (...) {
        chain.push_back("non-standard nested exception");
    }
}

keysearcher::cmd05::Key field_diagnostic_challenge()
{
    /* This fixed, synthetic vector is unrelated to a campaign. A stable vector
     * lets a maintainer reproduce a report without serializing a candidate key
     * or search target into the bundle. */
    return keysearcher::make_maximum_fibre_challenge(
        std::array<std::uint8_t, 4U>{0x39U, 0xA7U, 0x14U, 0xE2U});
}

std::string diagnostic_capture_time()
{
    const std::time_t now = std::chrono::system_clock::to_time_t(
        std::chrono::system_clock::now());
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now) != 0) {
#else
    if (gmtime_r(&now, &utc) == nullptr) {
#endif
        throw std::runtime_error("cannot convert diagnostic capture time");
    }
    std::ostringstream output;
    output << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return output.str();
}

DiagnosticAttempt run_field_diagnostic_attempt(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::GpuProviderRegistry& gpu_providers,
    keysearcher::OperatorLog& log, std::string_view context)
{
    DiagnosticAttempt attempt;
    const auto started = std::chrono::steady_clock::now();
    std::unique_ptr<keysearcher::SearchBackend> backend;
    try {
        BackendOperationWatchdog watchdog(
            log, std::string(context), "Field-diagnostic conformance checks");
        attempt.failed_stage = "device_creation";
        backend = make_backend(executor, gpu_providers);
        attempt.backend_version = std::string(backend->backend_version());
        attempt.configuration_fingerprint =
            std::string(backend->configuration_fingerprint());
        attempt.failed_stage = "conformance";
        attempt.report = keysearcher::run_backend_conformance_test(
            *backend, field_diagnostic_challenge());
        attempt.failed_stage.clear();
    } catch (const std::exception& error) {
        append_exception_chain(error, attempt.errors);
    } catch (...) {
        attempt.errors.push_back("non-standard diagnostic exception");
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    attempt.duration_ms = static_cast<std::uint64_t>(elapsed.count());
    return attempt;
}

std::string classify_field_diagnostic_failure(
    const DiagnosticAttempt& attempt)
{
    if (attempt.failed_stage == "device_creation") {
        return "runtime_driver_or_device_creation_failure";
    }
    std::string combined;
    for (const std::string& error : attempt.errors) {
        combined += error;
        combined.push_back(' ');
    }
    for (char& character : combined) {
        character = static_cast<char>(
            std::tolower(static_cast<unsigned char>(character)));
    }
    if (combined.find("candidate count") != std::string::npos ||
        combined.find("progress") != std::string::npos) {
        return "accounting_or_progress_mismatch";
    }
    if (combined.find("candidate rejected") != std::string::npos ||
        combined.find("did not recover") != std::string::npos ||
        combined.find("unexpected candidate") != std::string::npos) {
        return "hardware_result_mismatch";
    }
    if (combined.find("provider_status=") != std::string::npos ||
        combined.find("hip_status=") != std::string::npos ||
        combined.find("sycl_error=") != std::string::npos ||
        combined.find("cuda_status=") != std::string::npos) {
        return "provider_runtime_operation_failure";
    }
    return "conformance_failure";
}

bool gpu_selected_for_diagnostics(
    const keysearcher::DiscoveredGpu& device,
    const keysearcher::ExecutorSelection& selection)
{
    return selection.gpu_ids.empty() ||
           std::find(selection.gpu_ids.begin(), selection.gpu_ids.end(),
                     device.stable_id) != selection.gpu_ids.end();
}

std::optional<std::string> diagnostic_node_id(
    const std::filesystem::path& state_directory)
{
    if (state_directory.empty()) {
        return std::nullopt;
    }
    const std::optional<keysearcher::NodeIdentity> identity =
        keysearcher::load_node_identity(state_directory / "node.identity");
    if (!identity) {
        return std::nullopt;
    }
    validate_node_identity(*identity);
    return identity->node_id;
}


}  // namespace

bool run_field_diagnostics(
    keysearcher::OperatorLog& log,
    const Options& options,
    const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus,
    const keysearcher::GpuProviderRegistry& gpu_providers)
{
    log.status("Running offline GPU field diagnostics; no results will be "
               "uploaded automatically.");
    keysearcher::FieldDiagnosticBundle bundle{
        diagnostic_capture_time(), "fail", std::string(kWorkerVersion),
        std::string(kSourceRevision),
        options.artifact_sha256, diagnostic_node_id(options.state_directory),
        keysearcher::platform::diagnostic_system_information(),
        gpu_providers.warnings(), {}};

    bool passed = true;
    std::size_t selected_count = 0U;
    for (const keysearcher::DiscoveredGpu& device : discovered_gpus) {
        if (!gpu_selected_for_diagnostics(device,
                                          options.executor_selection)) {
            continue;
        }
        ++selected_count;
        log.status(device.display_name,
                   "Running field-diagnostic conformance checks...");
        const keysearcher::ExecutorSpec executor{
            "diagnostic-gpu", keysearcher::BackendKind::gpu, 0U, false,
            0U, true, device.reference, std::nullopt};
        keysearcher::DelayedProgress first_progress(
            log, device.display_name, "Field-diagnostic conformance checks");
        const DiagnosticAttempt first =
            run_field_diagnostic_attempt(
                executor, gpu_providers, log, device.display_name);
        first_progress.complete();
        keysearcher::FieldDiagnosticExecutor report;
        report.provider_kind = device.reference.provider_name;
        report.device_class = keysearcher::diagnostic_device_class(
            device.reference.provider_name, device.compute_major,
            device.compute_minor);
        report.backend_version = first.backend_version;
        report.configuration_fingerprint = first.configuration_fingerprint;
        report.execution_profile = keysearcher::diagnostic_execution_profile(
            device.reference.provider_name);
        report.maximum_device_allocation_bytes =
            keysearcher::diagnostic_maximum_device_allocation_bytes(
                device.reference.provider_name);
        report.first_run = first.report;
        report.first_run_duration_ms = first.duration_ms;
        if (first.report) {
            report.status = "pass";
            report.repeatability = "not_repeated_first_run_passed";
            log.status(device.display_name,
                       "Field-diagnostic conformance checks passed.");
        } else {
            passed = false;
            report.status = "fail";
            report.failed_stage = first.failed_stage;
            report.failure_class =
                classify_field_diagnostic_failure(first);
            report.error_chain = first.errors;
            log.warning(device.display_name,
                        "The first field-diagnostic run failed; repeating it "
                        "with a fresh backend to determine repeatability.");
            keysearcher::DelayedProgress repeated_progress(
                log, device.display_name,
                "Repeated field-diagnostic conformance checks");
            const DiagnosticAttempt repeated =
                run_field_diagnostic_attempt(
                    executor, gpu_providers, log, device.display_name);
            repeated_progress.complete();
            report.repeated_run = repeated.report;
            report.repeated_run_duration_ms = repeated.duration_ms;
            report.error_chain.insert(report.error_chain.end(),
                                      repeated.errors.begin(),
                                      repeated.errors.end());
            report.repeatability = repeated.report
                ? "not_reproduced_on_fresh_backend"
                : "reproduced_on_fresh_backend";
            log.warning(device.display_name,
                        repeated.report
                            ? "The failure did not recur; both attempts are "
                              "recorded in the bundle."
                            : "The failure recurred and is recorded in the "
                              "bundle.");
        }
        bundle.executors.push_back(std::move(report));
    }
    if (selected_count == 0U) {
        passed = false;
        log.warning("No compatible GPU was available for field diagnostics.");
        bundle.discovery_diagnostics.push_back(
            options.executor_selection.gpu_ids.empty()
                ? "no compatible GPU was discovered"
                : "a requested GPU was not discovered");
    } else if (!options.executor_selection.gpu_ids.empty() &&
               selected_count != options.executor_selection.gpu_ids.size()) {
        passed = false;
        bundle.discovery_diagnostics.push_back(
            "one or more requested GPUs were not discovered");
    }

    bundle.status = passed ? "pass" : "fail";
    const std::string document =
        keysearcher::serialize_field_diagnostic_bundle(bundle) + "\n";
    keysearcher::platform::write_private_file_exclusive(
        options.diagnostic_bundle_path, document);
    log.status("Wrote field diagnostic bundle to " +
               options.diagnostic_bundle_path.string() + ".");
    log.warning(
        "Privacy warning: review it before sharing. If present, the node UUID "
        "links the report to server-side activity; the bundle is not uploaded "
        "automatically.");
    return passed;
}



}  // namespace keysearcher::worker
