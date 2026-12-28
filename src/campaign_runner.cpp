/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Campaign resource ownership and executor concurrency. Provider discovery and
 * option parsing are completed by the application before entering this module.
 */
#include "campaign_runner.hpp"

#include <keysearcher/backend_self_test.hpp>

#include "backend_watchdog.hpp"
#include "campaign_worker.hpp"
#include "delayed_progress.hpp"
#include "executor_failure_policy.hpp"
#include "platform.hpp"
#include "worker_diagnostics.hpp"
#include "worker_format.hpp"
#include "worker_http.hpp"
#include "worker_identity.hpp"
#include "worker_state.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace keysearcher::worker {
namespace {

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

struct ExecutorRun {
    std::string server;
    std::filesystem::path state_path;
    keysearcher::ExecutorSpec executor;
    ExecutorPresentation presentation;
    // run_campaign() owns this immutable registry until every executor future
    // joins, so executor tasks may retain a non-owning pointer.
    const keysearcher::GpuProviderRegistry* gpu_providers;
    keysearcher::OperatorLog* log;
    std::optional<keysearcher::NodeIdentity> shared_node;
    // The first executor which successfully registers owns the one optional
    // profile-link request; skipped or restarting peers cannot replace it.
    std::shared_ptr<std::atomic<bool>> profile_link_claimed;
    bool register_only;
    bool once;
    std::optional<std::chrono::steady_clock::time_point> campaign_deadline;
    /* Accelerator initialization is completed before applying the automatic
     * CPU fallback policy. The first attempt consumes that backend; retries
     * construct a fresh instance through the normal provider path. */
    std::unique_ptr<keysearcher::SearchBackend> initial_backend;
};

/* Convert the configured duration into one process-wide steady-clock deadline.
 * The supervising thread raises the existing graceful-drain request at expiry;
 * active backends therefore finish their current assignment, while idle and
 * reconnecting executors wake promptly instead of waiting for another poll. */
class CampaignDeadline {
public:
    CampaignDeadline(std::optional<std::chrono::seconds> maximum_run_time,
                     keysearcher::OperatorLog& log)
    {
        if (!maximum_run_time) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto available = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::time_point::max() - now);
        if (*maximum_run_time > available) {
            throw std::invalid_argument(
                "--max-run-time exceeds the platform clock range");
        }
        deadline_ = now + *maximum_run_time;
        supervisor_ = std::thread(&CampaignDeadline::wait, this, &log);
    }

    ~CampaignDeadline()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        changed_.notify_one();
        if (supervisor_.joinable()) {
            supervisor_.join();
        }
    }

    CampaignDeadline(const CampaignDeadline&) = delete;
    CampaignDeadline& operator=(const CampaignDeadline&) = delete;

    std::optional<std::chrono::steady_clock::time_point> deadline() const
    {
        return deadline_;
    }

private:
    void wait(keysearcher::OperatorLog* log)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (changed_.wait_until(lock, *deadline_, [&] { return stopped_; })) {
            return;
        }
        lock.unlock();
        log->status("Maximum run time reached; finishing current work.");
        keysearcher::platform::request_shutdown(
            keysearcher::platform::ShutdownRequest::drain);
    }

    std::optional<std::chrono::steady_clock::time_point> deadline_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopped_ = false;
    std::thread supervisor_;
};

enum class ExecutorOutcome {
    admitted,
    skipped,
    failed,
};

enum class ExecutorRecoveryAction {
    retry,
    stop,
    fail_process,
};

class ExecutorAdmissionFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

constexpr auto kExecutorRestartDelay = std::chrono::seconds(5);
constexpr auto kExecutorRestartPollInterval = std::chrono::milliseconds(100);

std::string profile_url(std::string server, std::string_view path)
{
    while (!server.empty() && server.back() == '/') {
        server.pop_back();
    }
    return server + std::string(path);
}

bool wait_for_work_or_shutdown()
{
    constexpr unsigned kWaitIntervals = 150U;
    constexpr auto kWaitInterval = std::chrono::milliseconds(200);
    for (unsigned interval = 0U; interval < kWaitIntervals; ++interval) {
        if (keysearcher::platform::shutdown_request() !=
            keysearcher::platform::ShutdownRequest::none) {
            return false;
        }
        std::this_thread::sleep_for(kWaitInterval);
    }
    return true;
}

void report_shutdown_complete(keysearcher::OperatorLog& log)
{
    if (keysearcher::platform::shutdown_request() !=
        keysearcher::platform::ShutdownRequest::none) {
        log.status("Shutdown complete.");
    }
}

bool run_executor_attempt(ExecutorRun& run,
                          ExecutorFailurePolicy& failure_policy)
{
    keysearcher::OperatorLog& log = *run.log;
    const std::string& context = run.presentation.display_name;
    report_startup_diagnostic(log, run.executor, run.presentation);
    std::unique_ptr<keysearcher::SearchBackend> backend;
    {
        BackendOperationWatchdog diagnostic_watchdog(
            log, context, "Backend startup and diagnostics");
        if (run.initial_backend) {
            backend = std::move(run.initial_backend);
        } else {
            backend = make_backend(run.executor, *run.gpu_providers);
        }
        report_fpga_capabilities(
            log, run.executor, run.presentation, *backend);
        report_fpga_telemetry(log, run.executor, run.presentation, *backend);
        report_gpu_policy_and_telemetry(
            log, run.executor, run.presentation, *backend);
        const unsigned diagnostic_steps =
            keysearcher::kBackendSmokeSelfTestVectorCount +
            (run.executor.backend_kind == keysearcher::BackendKind::gpu
                 ? keysearcher::kBackendRandomizedSelfTestVectorCount
                 : 0U);
        keysearcher::DelayedProgress diagnostic_progress(
            log, context, "Startup diagnostics");
        const keysearcher::BackendSelfTestReport self_test =
            keysearcher::run_backend_self_test(
                *backend,
                SelfTestProgressObserver(
                    diagnostic_progress, diagnostic_watchdog, 0U,
                    keysearcher::kBackendSmokeSelfTestVectorCount,
                    diagnostic_steps));
        const std::optional<keysearcher::BackendSelfTestReport>
            randomized_self_test = qualify_gpu_backend(
                run.executor, *backend,
                SelfTestProgressObserver(
                    diagnostic_progress, diagnostic_watchdog,
                    keysearcher::kBackendSmokeSelfTestVectorCount,
                    keysearcher::kBackendRandomizedSelfTestVectorCount,
                    diagnostic_steps));
        diagnostic_progress.complete();
        log.status(context,
                   self_test_summary(run.presentation.stable_id, *backend,
                                     self_test));
        if (randomized_self_test) {
            log.status(context,
                       randomized_self_test_summary(*randomized_self_test));
        }
    }
    std::optional<std::uint64_t> measured_rate;
    if (run.executor.backend_kind == keysearcher::BackendKind::cpu) {
        measured_rate = benchmark_backend(
            log, context, *backend, run.presentation.display_name);
        const keysearcher::CpuAdmissionDecision admission =
            keysearcher::evaluate_cpu_admission(
                *measured_rate, run.executor.minimum_rate,
                run.executor.required);
        if (admission != keysearcher::CpuAdmissionDecision::admit) {
            const std::string reason =
                "CPU benchmark " + format_count(*measured_rate) +
                " candidates/s across " +
                std::to_string(run.executor.cpu_threads) +
                " configured thread(s) is below the aggregate minimum " +
                format_count(run.executor.minimum_rate) + " candidates/s";
            if (admission == keysearcher::CpuAdmissionDecision::reject) {
                /* A required minimum-rate rejection is a deterministic policy
                 * decision, not a backend fault that rebuilding can repair. */
                throw ExecutorAdmissionFailure(reason);
            }
            log.status(context, "Skipping CPU executor: " + reason + ".");
            return false;
        }
    }
    keysearcher::WorkerState state(run.state_path);
    const keysearcher::WorkerIdentity identity =
        load_or_create_identity(state, backend->kind(), run.shared_node);
    if (!run.shared_node) {
        log.status("Node UUID: " + identity.node_id + ".");
    }
    CampaignWorker worker(run.server, identity, state, *backend, log, context,
                          run.campaign_deadline);
    try {
        worker.register_worker(run.presentation.hardware_model);
        log.status(context, "Registered node " + identity.node_id +
                                ", executor " + identity.executor_id + ".");
        bool unclaimed = false;
        if (run.profile_link_claimed->compare_exchange_strong(unclaimed, true)) {
            try {
                const std::optional<std::string> path =
                    worker.request_profile_path();
                if (path) {
                    log.status("Name this contributor node: " +
                               profile_url(run.server, *path) +
                               " (keep this one-time link private).");
                }
            } catch (const std::exception& error) {
                log.warning(context,
                            "Could not create the optional node profile link: " +
                                std::string(error.what()));
            }
        }
        if (!run.register_only) {
            worker.replay_deferred_reports();
            worker.report_benchmark(
                run.presentation.display_name, measured_rate);
            for (;;) {
                if (keysearcher::platform::shutdown_request() !=
                    keysearcher::platform::ShutdownRequest::none) {
                    break;
                }
                const CampaignWorker::AssignmentResult result =
                    worker.run_assignment();
                if (result == CampaignWorker::AssignmentResult::completed) {
                    failure_policy.record_completed_assignment();
                }
                if (result == CampaignWorker::AssignmentResult::abandoned ||
                    run.once ||
                    keysearcher::platform::shutdown_request() !=
                        keysearcher::platform::ShutdownRequest::none) {
                    break;
                }
                if (result == CampaignWorker::AssignmentResult::no_work &&
                    !wait_for_work_or_shutdown()) {
                    break;
                }
            }
        }
    } catch (const IdleShutdown&) {
        // A signal while no assignment is computing is a successful, normal
        // drain even if the control plane happens to be unavailable.
    }
    return true;
}

bool wait_for_executor_restart()
{
    const auto deadline = std::chrono::steady_clock::now() +
                          kExecutorRestartDelay;
    while (std::chrono::steady_clock::now() < deadline) {
        if (keysearcher::platform::shutdown_request() !=
            keysearcher::platform::ShutdownRequest::none) {
            return false;
        }
        std::this_thread::sleep_for(kExecutorRestartPollInterval);
    }
    return true;
}

ExecutorRecoveryAction prepare_executor_restart(
    const ExecutorRun& run, ExecutorFailurePolicy& failure_policy,
    std::string_view detail)
{
    const ExecutorFailureAction action = failure_policy.record_failure();
    const unsigned failures = failure_policy.consecutive_failures();
    const std::string failure_count =
        std::to_string(failures) + " of " +
        std::to_string(ExecutorFailurePolicy::maximum_consecutive_failures);
    if (action == ExecutorFailureAction::restart_process) {
        run.log->error(
            run.presentation.display_name,
            "Executor failure " + failure_count + ": " +
                std::string(detail) +
                ". Durable assignment state, if present, remains available; "
                "exiting for service-manager restart.");
        /* A backend call cannot be cancelled portably. The failed call has
         * already unwound here, while other executors observe abandonment at
         * their next durable progress boundary and release work if possible. */
        keysearcher::platform::request_shutdown(
            keysearcher::platform::ShutdownRequest::abandon);
        return ExecutorRecoveryAction::fail_process;
    }

    run.log->warning(
        run.presentation.display_name,
        "Executor failure " + failure_count + ": " + std::string(detail) +
            ". Durable assignment state, if present, remains available; "
            "restarting the executor in " +
            std::to_string(kExecutorRestartDelay.count()) + " seconds.");
    if (wait_for_executor_restart()) {
        return ExecutorRecoveryAction::retry;
    }
    return ExecutorRecoveryAction::stop;
}

ExecutorOutcome stopped_executor_outcome(ExecutorRecoveryAction recovery)
{
    if (recovery == ExecutorRecoveryAction::stop) {
        return ExecutorOutcome::admitted;
    }
    if (recovery == ExecutorRecoveryAction::fail_process) {
        return ExecutorOutcome::failed;
    }
    throw std::logic_error("retry action does not stop an executor");
}

ExecutorOutcome run_executor(ExecutorRun run)
{
    ExecutorFailurePolicy failure_policy;
    for (;;) {
        try {
            return run_executor_attempt(run, failure_policy)
                ? ExecutorOutcome::admitted
                : ExecutorOutcome::skipped;
        } catch (const ExecutorAdmissionFailure& error) {
            /* Admission rejection is a fatal configuration result. Wake peer
             * executors immediately instead of leaving the future collector
             * blocked behind otherwise healthy campaign loops. */
            run.log->error(run.presentation.display_name, error.what());
            keysearcher::platform::request_shutdown(
                keysearcher::platform::ShutdownRequest::abandon);
            return ExecutorOutcome::failed;
        } catch (const std::exception& error) {
            if (keysearcher::platform::shutdown_request() !=
                keysearcher::platform::ShutdownRequest::none) {
                return ExecutorOutcome::admitted;
            }
            const ExecutorRecoveryAction recovery = prepare_executor_restart(
                run, failure_policy, error.what());
            if (recovery != ExecutorRecoveryAction::retry) {
                return stopped_executor_outcome(recovery);
            }
        } catch (...) {
            if (keysearcher::platform::shutdown_request() !=
                keysearcher::platform::ShutdownRequest::none) {
                return ExecutorOutcome::admitted;
            }
            const ExecutorRecoveryAction recovery = prepare_executor_restart(
                run, failure_policy, "unknown non-standard exception");
            if (recovery != ExecutorRecoveryAction::retry) {
                return stopped_executor_outcome(recovery);
            }
        }
    }
}

struct PreparedCampaignExecutors {
    std::vector<ExecutorSpec> specs;
    std::vector<std::unique_ptr<keysearcher::SearchBackend>> initial_backends;
};

struct InitializedAccelerator {
    std::string instance_name;
    std::unique_ptr<keysearcher::SearchBackend> backend;
};

/* Initialize accelerator mechanisms before deciding whether automatic CPU
 * search is needed. Successfully created backends are retained for their first
 * executor attempt, avoiding a second device open and preserving the exact
 * initialization result on which the selection decision was based. */
PreparedCampaignExecutors prepare_campaign_executors(
    keysearcher::OperatorLog& log, const std::vector<ExecutorSpec>& candidates,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers)
{
    std::vector<std::string> initialized_accelerators;
    std::vector<InitializedAccelerator> initialized_backends;
    initialized_backends.reserve(candidates.size());

    for (const ExecutorSpec& candidate : candidates) {
        if (candidate.backend_kind == BackendKind::cpu) {
            continue;
        }
        try {
            const ExecutorPresentation presentation =
                describe_executor(candidate, discovered_gpus);
            log.status(presentation.display_name, "Initializing accelerator...");
            initialized_backends.push_back(InitializedAccelerator{
                candidate.instance_name,
                make_backend(candidate, gpu_providers),
            });
            initialized_accelerators.push_back(candidate.instance_name);
        } catch (const std::exception& error) {
            const ExecutorPresentation presentation =
                describe_executor(candidate, discovered_gpus);
            log.warning(
                presentation.display_name,
                "Accelerator initialization failed; the CPU fallback remains "
                "eligible when configured, and this executor will retry "
                "under the normal recovery policy. Details: " +
                    std::string(error.what()));
        }
    }

    PreparedCampaignExecutors prepared;
    prepared.specs = keysearcher::apply_accelerator_cpu_policy(
        candidates, initialized_accelerators);
    prepared.initial_backends.reserve(prepared.specs.size());
    for (const ExecutorSpec& selected : prepared.specs) {
        std::unique_ptr<keysearcher::SearchBackend> backend;
        for (InitializedAccelerator& initialized : initialized_backends) {
            if (initialized.instance_name == selected.instance_name) {
                backend = std::move(initialized.backend);
                break;
            }
        }
        prepared.initial_backends.push_back(std::move(backend));
    }
    return prepared;
}

void report_campaign_configuration(keysearcher::OperatorLog& log,
                                   const Options& options,
                                   const std::vector<ExecutorSpec>& executors)
{
    log.status("Server: " + options.server);
    const std::filesystem::path& state_location = options.state_path.empty()
        ? options.state_directory
        : options.state_path;
    log.status("State: " + state_location.string());
    log.status("Selected " + std::to_string(executors.size()) + " executor" +
               (executors.size() == 1U ? "." : "s."));
    if (options.maximum_run_time) {
        const auto seconds = options.maximum_run_time->count();
        log.status("Maximum run time: " + std::to_string(seconds) +
                   (seconds == 1 ? " second" : " seconds") +
                   " (active work drains at the deadline).");
    }

    bool cpu_selected = false;
    bool accelerator_selected = false;
    for (const ExecutorSpec& executor : executors) {
        cpu_selected = cpu_selected ||
            executor.backend_kind == BackendKind::cpu;
        accelerator_selected = accelerator_selected ||
            executor.backend_kind != BackendKind::cpu;
    }
    if (options.executor_selection.enable_cpu && !cpu_selected &&
        accelerator_selected) {
        log.status(
            "Host CPU omitted because an accelerator initialized. Supply a "
            "CPU-specific option to run both.");
    }
}


}  // namespace

bool run_campaign(
    OperatorLog& log, const Options& options,
    const std::vector<ExecutorSpec>& executor_specs,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers)
{
    const CurlRuntime curl_runtime;
    keysearcher::platform::install_shutdown_handlers();
    CampaignDeadline campaign_deadline(options.maximum_run_time, log);
    PreparedCampaignExecutors prepared = prepare_campaign_executors(
        log, executor_specs, discovered_gpus, gpu_providers);
    if (!options.state_path.empty() && prepared.specs.size() != 1U) {
        throw std::invalid_argument(
            "multiple executors require --state-dir instead of --state");
    }
    report_campaign_configuration(log, options, prepared.specs);
    const auto profile_link_claimed =
        std::make_shared<std::atomic<bool>>(false);

    if (!options.state_path.empty()) {
        const ExecutorOutcome outcome = run_executor(ExecutorRun{
            options.server,
            options.state_path,
            prepared.specs.front(),
            describe_executor(prepared.specs.front(), discovered_gpus),
            &gpu_providers,
            &log,
            std::nullopt,
            profile_link_claimed,
            options.register_only,
            options.once,
            campaign_deadline.deadline(),
            std::move(prepared.initial_backends.front()),
        });
        report_shutdown_complete(log);
        return outcome == ExecutorOutcome::admitted;
    }

    keysearcher::platform::prepare_private_state_directory(
        options.state_directory);
    const keysearcher::NodeIdentity node = load_or_create_shared_node(
        options.state_directory / "node.identity");
    log.status("Node UUID: " + node.node_id + ".");

    std::vector<std::future<ExecutorOutcome>> executors;
    executors.reserve(prepared.specs.size());
    for (std::size_t index = 0; index < prepared.specs.size(); ++index) {
        const keysearcher::ExecutorSpec& executor = prepared.specs[index];
        ExecutorRun run{
            options.server,
            options.state_directory /
                ("executor-" + executor.instance_name + ".db"),
            executor,
            describe_executor(executor, discovered_gpus),
            &gpu_providers,
            &log,
            node,
            profile_link_claimed,
            options.register_only,
            options.once,
            campaign_deadline.deadline(),
            std::move(prepared.initial_backends[index]),
        };
        executors.push_back(
            std::async(std::launch::async, run_executor, std::move(run)));
    }

    bool failed = false;
    std::size_t admitted = 0U;
    for (std::size_t index = 0; index < executors.size(); ++index) {
        try {
            const ExecutorOutcome outcome = executors[index].get();
            if (outcome == ExecutorOutcome::admitted) {
                ++admitted;
            } else if (outcome == ExecutorOutcome::failed) {
                failed = true;
            }
        } catch (const std::exception& error) {
            failed = true;
            log.error(prepared.specs[index].instance_name, error.what());
        }
    }
    if (!failed && admitted == 0U) {
        log.error("No executor met its admission requirements.");
        failed = true;
    }
    report_shutdown_complete(log);
    return !failed;
}

}  // namespace keysearcher::worker
