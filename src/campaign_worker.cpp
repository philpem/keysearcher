/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Campaign assignment and evidence lifecycle for one concrete executor.
 */
#include "campaign_worker.hpp"

#include "backend_watchdog.hpp"
#include "delayed_progress.hpp"
#include "platform.hpp"
#include "reconnect_policy.hpp"
#include "worker_cli.hpp"
#include "worker_diagnostics.hpp"
#include "worker_format.hpp"
#include "worker_http.hpp"
#include "worker_identity.hpp"
#include "worker_protocol.hpp"

#include <algorithm>
#include <chrono>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace keysearcher::worker {
namespace {

std::string hex_key(const keysearcher::cmd05::Key& key)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const std::uint8_t byte : key) {
        output << std::setw(2) << static_cast<unsigned>(byte);
    }
    return output.str();
}


}  // namespace

const char* IdleShutdown::what() const noexcept
{
    return "shutdown requested while waiting for the control plane";
}

class CampaignWorker::Impl {
public:
    Impl(std::string server, keysearcher::WorkerIdentity identity,
         keysearcher::WorkerState& state,
         const keysearcher::SearchBackend& backend,
         keysearcher::OperatorLog& log, std::string context,
         std::optional<std::chrono::steady_clock::time_point> campaign_deadline)
        : identity_(std::move(identity)),
          http_(std::move(server), identity_, state, log, context),
          state_(state), backend_(backend), log_(log),
          context_(std::move(context)), campaign_deadline_(campaign_deadline)
    {
    }

    // Register the durable identities and drive one assignment at a time.
    void register_worker(std::string_view hardware_model)
    {
        const std::string registration =
            keysearcher::worker_protocol::serialize_node_registration(identity_);
        require_status(wait_for_control_plane([&](bool single_attempt) {
                           return http_.post("register-node", "/api/worker/v1/nodes",
                                             registration, false, single_attempt);
                       }),
                       200, 201);
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        const std::string executor_registration =
            keysearcher::worker_protocol::serialize_executor_registration(
                backend_.kind(), kWorkerVersion, backend_.backend_version(),
                backend_.configuration_fingerprint(), hardware_model);
        require_status(wait_for_control_plane([&](bool single_attempt) {
                           return http_.put("register-executor", executor_path,
                                            executor_registration, single_attempt);
                       }),
                       200, 201);
    }

    std::optional<std::string> request_profile_path()
    {
        const std::string path = "/api/worker/v1/nodes/" + identity_.node_id +
                                 "/profile-claim";
        const HttpResponse response =
            http_.post("profile-claim", path, "{}", true, true);
        // Older servers do not implement owner-editable profiles. Registration
        // remains compatible while the control plane is rolled out first.
        if (response.status == 404 || response.status == 405) {
            return std::nullopt;
        }
        require_status(response, 200);
        return keysearcher::worker_protocol::parse_profile_path(
            response.body, identity_.node_id);
    }

    void report_benchmark(
        std::string_view display_name,
        std::optional<std::uint64_t> measured_rate = std::nullopt)
    {
        const std::uint64_t rate = measured_rate ? *measured_rate
                                                 : benchmark_backend(
                                                       log_, context_, backend_,
                                                       display_name);
        log_.status(context_, "Benchmarked " + std::string(backend_.kind()) +
                                  " backend at " + format_count(rate) +
                                  " candidates/s.");
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        require_status(wait_for_control_plane([&](bool single_attempt) {
                           return http_.post(
                               "benchmark",
                               executor_path + "/benchmark",
                               keysearcher::worker_protocol::serialize_benchmark(rate),
                               true, single_attempt);
                       }),
                       200);
    }

    void replay_deferred_reports()
    {
        for (const keysearcher::PendingRequest& request :
             state_.pending_operations()) {
            const bool benchmark = request.operation == "benchmark" ||
                                   request.operation.rfind("benchmark:", 0) == 0;
            const bool diagnostic =
                request.operation.rfind("diagnostic:", 0) == 0;
            if (benchmark) {
                // A retained benchmark belongs to the previous process
                // session. Registration already started a new server session,
                // so discard stale timing and let the caller benchmark the
                // current backend rather than replaying or skipping it.
                state_.complete_operation(request.operation);
                log_.status(context_,
                            "Discarded a deferred benchmark from a previous "
                            "process session.");
                continue;
            }
            if (!diagnostic) {
                continue;
            }
            const HttpResponse response = wait_for_control_plane(
                [&](bool single_attempt) {
                    return http_.replay(request, single_attempt);
                });
            require_status(response, 200, 201);
            if (!keysearcher::worker_protocol::parse_diagnostic_passed(
                    response.body)) {
                throw std::runtime_error(
                    "backend failed a retained server diagnostic");
            }
            state_.complete_operation(request.operation);
            log_.status(context_, "Submitted retained diagnostic result.");
        }
    }

    AssignmentResult run_assignment()
    {
        try {
            return run_assignment_once();
        } catch (const AssignmentInactive&) {
            current_assignment_ = nullptr;
            return AssignmentResult::released;
        }
    }

private:
    class AssignmentAbandoned {};
    class AssignmentInactive {};

    AssignmentResult run_assignment_once()
    {
        const std::string executor_path = "/api/worker/v1/nodes/" +
                                          identity_.node_id + "/executors/" +
                                          identity_.executor_id;
        std::optional<keysearcher::StoredAssignment> assignment =
            recover_assignment();
        if (!assignment) {
            try {
                assignment = request_assignment(executor_path);
            } catch (const AssignmentAbandoned&) {
                return AssignmentResult::abandoned;
            }
        }
        if (!assignment) {
            if (!idle_) {
                log_.status(context_,
                            "Idle: no work is currently available; checking "
                            "again every 30 seconds.");
                idle_ = true;
            }
            return AssignmentResult::no_work;
        }
        idle_ = false;
        validate_assignment(*assignment);

        // A previous process may have finished the search and persisted its
        // completion before losing the response. Replay that evidence without
        // recomputing the assignment or creating a different completion body.
        if (has_pending_completion(*assignment)) {
            current_assignment_ = &*assignment;
            try {
                flush_assignment_evidence(*assignment);
            } catch (const AssignmentAbandoned&) {
                current_assignment_ = nullptr;
                return AssignmentResult::abandoned;
            }
            current_assignment_ = nullptr;
            state_.clear_assignment();
            log_.status(context_, "Submitted retained completion for assignment " +
                                      assignment->assignment_id + ".");
            return AssignmentResult::completed;
        }

        resume_groups_ = assignment->groups_completed;
        resume_candidates_ = assignment->candidates_tested;
        resume_elapsed_ms_ = assignment->elapsed_ms.value_or(0U);
        active_candidates_found_ = assignment->candidates_found;
        active_candidates_tested_ = resume_candidates_;
        active_groups_completed_ = resume_groups_;
        if (!assignment->elapsed_ms && resume_candidates_ != 0U) {
            // The previous release did not retain active time. Completing its
            // partial assignment would divide total coverage by only this
            // process's time, so release it without contributing a rate.
            log_.warning(
                context_, "Releasing a legacy partial assignment because its "
                          "prior active search time is unavailable.");
            current_assignment_ = &*assignment;
            const bool released = report_abandonment(
                *assignment, std::chrono::steady_clock::duration::zero());
            current_assignment_ = nullptr;
            return released ? AssignmentResult::released
                            : AssignmentResult::abandoned;
        }
        if (keysearcher::platform::shutdown_request() !=
            keysearcher::platform::ShutdownRequest::none) {
            report_abandonment(*assignment, std::chrono::milliseconds(1));
            return AssignmentResult::abandoned;
        }

        current_assignment_ = &*assignment;
        next_heartbeat_ = std::chrono::steady_clock::now();
        const auto start = std::chrono::steady_clock::now();
        assignment_started_ = start;
        next_operator_progress_ = start + kOperatorProgressInterval;
        keysearcher::SearchResult result{};
        try {
            BackendOperationWatchdog watchdog(
                log_, context_, "Assignment " + assignment->assignment_id +
                                    " backend search");
            abandon_if_requested();
            result = backend_.search(
                assignment->first_group + resume_groups_, assignment->end_group,
                assignment->target,
                std::bind(&Impl::report_candidate, this, &watchdog,
                          std::placeholders::_1),
                std::bind(&Impl::report_progress, this, &watchdog,
                          std::placeholders::_1),
                std::bind(&Impl::maintain_assignment_during_pacing,
                          this, &watchdog));
        } catch (const AssignmentAbandoned&) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            current_assignment_ = nullptr;
            report_abandonment(*assignment, elapsed);
            return AssignmentResult::abandoned;
        } catch (...) {
            current_assignment_ = nullptr;
            throw;
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        current_assignment_ = nullptr;

        const std::uint64_t total_candidates = resume_candidates_ +
                                               result.candidates_tested;
        if (total_candidates != assignment->candidate_count) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend did not search the complete work unit");
        }
        const std::uint64_t run_elapsed =
            std::max<std::uint64_t>(1U, elapsed_milliseconds(elapsed));
        const std::uint64_t reported_elapsed = std::max<std::uint64_t>(
            1U, total_elapsed_milliseconds(elapsed));
        const std::string completion =
            keysearcher::worker_protocol::serialize_completion(
                active_candidates_found_ != 0U
                    ? keysearcher::worker_protocol::CompletionOutcome::candidate_reported
                    : keysearcher::worker_protocol::CompletionOutcome::not_found,
                total_candidates,
                reported_elapsed);
        state_.store_completion(assignment->assignment_id,
                                assignment_path(*assignment) + "/completion",
                                completion, uuid_v4());
        current_assignment_ = &*assignment;
        try {
            flush_assignment_evidence(*assignment);
        } catch (const AssignmentAbandoned&) {
            current_assignment_ = nullptr;
            log_.warning(
                context_, "Retained completed assignment " +
                              assignment->assignment_id +
                              " for evidence replay after restart.");
            return AssignmentResult::abandoned;
        }
        current_assignment_ = nullptr;
        state_.clear_assignment();
        const std::uint64_t measured_rate =
            average_rate(result.candidates_tested, run_elapsed);
        log_.status(context_,
                    "Completed assignment " + assignment->assignment_id + ": " +
                        format_count(total_candidates) + " total candidates; " +
                        format_count(result.candidates_tested) +
                        " searched in this run in " +
                        std::to_string(run_elapsed) + " ms (" +
                        format_count(measured_rate) +
                        " candidates/s); found " +
                        format_count(active_candidates_found_) + ".");
        return AssignmentResult::completed;
    }

    class DiagnosticProgressReporter {
    public:
        DiagnosticProgressReporter(keysearcher::DelayedProgress& progress,
                                   BackendOperationWatchdog& watchdog,
                                   std::uint64_t total_groups)
            : progress_(progress), watchdog_(watchdog),
              total_groups_(total_groups)
        {
        }

        void operator()(std::uint64_t groups_completed) const
        {
            Impl::abandon_if_requested();
            watchdog_.progress();
            progress_.update(groups_completed, total_groups_);
        }

    private:
        keysearcher::DelayedProgress& progress_;
        BackendOperationWatchdog& watchdog_;
        std::uint64_t total_groups_;
    };

    // Reconnect state is shared by all control-plane operations in this
    // executor so successes, failures and operator messages remain coherent.
    static std::uint64_t average_rate(std::uint64_t candidates,
                                      std::uint64_t elapsed_milliseconds)
    {
        const long double rate = static_cast<long double>(candidates) * 1000.0L /
                                 static_cast<long double>(elapsed_milliseconds);
        const long double maximum = static_cast<long double>(
            std::numeric_limits<std::uint64_t>::max());
        return rate >= maximum ? std::numeric_limits<std::uint64_t>::max()
                               : static_cast<std::uint64_t>(rate);
    }

    double reconnect_jitter() const
    {
        std::uint16_t random = 0;
        keysearcher::platform::secure_random(&random, sizeof(random));
        return static_cast<double>(random) /
                   static_cast<double>(std::numeric_limits<std::uint16_t>::max()) *
                   2.0 -
               1.0;
    }

    void record_control_plane_failure(bool active_assignment)
    {
        const bool was_offline = reconnect_.offline();
        const auto delay = reconnect_.record_failure(
            keysearcher::ReconnectPolicy::Clock::now(), reconnect_jitter());
        if (!was_offline) {
            if (active_assignment) {
                log_.warning(context_,
                             "Control plane unavailable; continuing the current "
                             "assignment locally.");
            } else {
                log_.warning(context_,
                             "Control plane unavailable; waiting to reconnect.");
            }
        }
        if (delay > last_logged_reconnect_delay_) {
            const auto display_delay = std::chrono::duration_cast<
                std::chrono::seconds>(delay + std::chrono::milliseconds(999));
            log_.status(context_, "Retrying the control plane in " +
                                      std::to_string(display_delay.count()) +
                                      " seconds.");
            last_logged_reconnect_delay_ = delay;
        }
    }

    void record_control_plane_success()
    {
        if (reconnect_.offline()) {
            log_.status(context_,
                        "Control plane connection restored; submitting retained "
                        "evidence.");
        }
        reconnect_.record_success();
        last_logged_reconnect_delay_ = std::chrono::milliseconds::zero();
    }

    void wait_for_reconnect()
    {
        const bool elapsed = keysearcher::interruptible_wait_until(
            reconnect_.next_attempt(),
            [] { return keysearcher::ReconnectPolicy::Clock::now(); },
            [](std::chrono::milliseconds delay) {
                std::this_thread::sleep_for(delay);
            },
            [&] {
                const auto request = keysearcher::platform::shutdown_request();
                return request == keysearcher::platform::ShutdownRequest::abandon ||
                       (current_assignment_ == nullptr &&
                        request != keysearcher::platform::ShutdownRequest::none);
            });
        if (!elapsed) {
            if (current_assignment_ != nullptr &&
                keysearcher::platform::shutdown_request() ==
                    keysearcher::platform::ShutdownRequest::abandon) {
                throw AssignmentAbandoned{};
            }
            throw IdleShutdown{};
        }
    }

    template <typename Operation>
    HttpResponse wait_for_control_plane(Operation operation)
    {
        for (;;) {
            if (reconnect_.offline()) {
                wait_for_reconnect();
            }
            try {
                HttpResponse response = operation(reconnect_.offline());
                record_control_plane_success();
                return response;
            } catch (const TransientHttpFailure&) {
                record_control_plane_failure(current_assignment_ != nullptr);
            }
        }
    }

    // Candidate, heartbeat and completion requests are persisted by
    // WorkerState and replayed in protocol order after an outage.
    bool has_pending_completion(
        const keysearcher::StoredAssignment& assignment) const
    {
        const std::string operation = "completion:" + assignment.assignment_id;
        const auto requests =
            state_.pending_assignment_evidence(assignment.assignment_id);
        return std::any_of(requests.begin(), requests.end(),
                           [&](const keysearcher::PendingAssignmentEvidence& evidence) {
                               return evidence.kind ==
                                          keysearcher::AssignmentEvidenceKind::completion &&
                                      evidence.request.operation == operation;
                           });
    }

    bool submit_pending_evidence_once(
        const keysearcher::StoredAssignment& assignment,
        bool force_single_attempt = false,
        std::size_t maximum_requests = std::numeric_limits<std::size_t>::max())
    {
        const bool single_attempt = force_single_attempt || reconnect_.offline();
        const auto requests =
            state_.pending_assignment_evidence(assignment.assignment_id);
        std::size_t submitted = 0;
        for (const keysearcher::PendingAssignmentEvidence& evidence : requests) {
            if (submitted == maximum_requests) {
                return false;
            }
            try {
                const keysearcher::PendingRequest& request = evidence.request;
                const HttpResponse response = http_.replay(request, single_attempt);
                if (response.status == 409 &&
                    keysearcher::worker_protocol::parse_problem_code(
                        response.body) == "assignment_not_active") {
                    record_control_plane_success();
                    discard_inactive_assignment(assignment,
                                                "the server rejected its evidence");
                    throw AssignmentInactive{};
                }
                const bool allows_created =
                    evidence.kind != keysearcher::AssignmentEvidenceKind::heartbeat;
                require_status(response, 200,
                               allows_created ? 201 : -1);
                state_.acknowledge_assignment_evidence(request.operation);
                record_control_plane_success();
                if (evidence.kind ==
                    keysearcher::AssignmentEvidenceKind::candidate) {
                    const std::size_t separator = request.operation.rfind(':');
                    const std::string candidate = separator == std::string::npos
                        ? request.operation
                        : request.operation.substr(separator + 1U);
                    log_.status(context_, "Server acknowledged candidate " +
                                              candidate + ".");
                }
                ++submitted;
            } catch (const TransientHttpFailure&) {
                record_control_plane_failure(true);
                return false;
            }
        }
        return true;
    }

    void flush_assignment_evidence(
        const keysearcher::StoredAssignment& assignment)
    {
        for (;;) {
            if (reconnect_.offline()) {
                wait_for_reconnect();
            }
            if (submit_pending_evidence_once(assignment)) {
                return;
            }
        }
    }

    static std::uint64_t elapsed_milliseconds(
        std::chrono::steady_clock::duration elapsed)
    {
        const auto milliseconds =
            std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        return milliseconds <= 0 ? 0U : static_cast<std::uint64_t>(milliseconds);
    }

    std::uint64_t total_elapsed_milliseconds(
        std::chrono::steady_clock::duration run_elapsed) const
    {
        const std::uint64_t segment = elapsed_milliseconds(run_elapsed);
        if (segment > std::numeric_limits<std::uint64_t>::max() -
                          resume_elapsed_ms_) {
            return std::numeric_limits<std::uint64_t>::max();
        }
        return resume_elapsed_ms_ + segment;
    }

    static void abandon_if_requested()
    {
        if (keysearcher::platform::shutdown_request() ==
            keysearcher::platform::ShutdownRequest::abandon) {
            throw AssignmentAbandoned{};
        }
    }

    // Return true only when the server accepted the release and its local
    // assignment state was cleared. Ambiguous failures remain replayable.
    bool report_abandonment(
        const keysearcher::StoredAssignment& assignment,
        std::chrono::steady_clock::duration elapsed)
    {
        // Candidate evidence must precede a terminal completion. If it cannot
        // be delivered in this bounded shutdown attempt, retain the assignment
        // rather than make those candidates inadmissible.
        if (!submit_pending_evidence_once(assignment, true, 1U)) {
            log_.warning(
                context_,
                "Could not submit retained assignment evidence before shutdown. "
                "Its local checkpoint was retained for recovery.");
            return false;
        }
        const std::uint64_t reported_elapsed = std::max<std::uint64_t>(
            1U, total_elapsed_milliseconds(elapsed));
        const std::string completion =
            keysearcher::worker_protocol::serialize_completion(
                keysearcher::worker_protocol::CompletionOutcome::execution_error,
                active_candidates_tested_, reported_elapsed);
        try {
            require_status(
                http_.post_before_shutdown(
                    "completion:" + assignment.assignment_id + ":" +
                        std::to_string(reported_elapsed),
                    assignment_path(assignment) + "/completion", completion),
                200, 201);
            state_.clear_assignment();
            log_.status(context_, "Released assignment " +
                                      assignment.assignment_id + " after " +
                                      format_count(active_candidates_tested_) +
                                      " completed candidates.");
            return true;
        } catch (const std::exception& error) {
            log_.warning(context_, "Could not release assignment " +
                                       assignment.assignment_id + ": " +
                                       error.what() +
                                       ". Its local checkpoint was retained for "
                                       "recovery.");
            return false;
        }
    }

    // Assignment acquisition and server-driven diagnostics share the same
    // reconnect policy but have distinct durable state requirements.
    std::string assignment_path(
        const keysearcher::StoredAssignment& assignment) const
    {
        return "/api/worker/v1/nodes/" + identity_.node_id + "/assignments/" +
               assignment.assignment_id;
    }

    std::optional<keysearcher::StoredAssignment> recover_assignment()
    {
        std::optional<keysearcher::StoredAssignment> assignment = state_.assignment();
        if (!assignment) {
            return std::nullopt;
        }
        const HttpResponse response = wait_for_control_plane(
            [&](bool single_attempt) {
                return http_.get("recover-assignment",
                                 assignment_path(*assignment), single_attempt);
            });
        require_status(response, 200);
        const std::string remote_state =
            keysearcher::worker_protocol::parse_assignment_state(
                response.body, assignment->assignment_id);
        /* A forced-shutdown completion moves the remote assignment to failed.
         * If its response was lost, the retained local copy must not block the
         * next process from requesting the now-reassignable work. */
        if (remote_state == "completed" || remote_state == "cancelled" ||
            remote_state == "failed") {
            state_.clear_assignment();
            return std::nullopt;
        }
        if (remote_state == "expired") {
            discard_inactive_assignment(*assignment,
                                        "the server reports that it expired");
            return std::nullopt;
        }
        if (remote_state != "leased") {
            throw std::runtime_error("server returned unsupported assignment state: " +
                                     remote_state);
        }
        log_.status(context_, "Resuming assignment " + assignment->assignment_id +
                                  " after " +
                                  format_count(assignment->groups_completed) +
                                  " completed fibre groups.");
        return assignment;
    }

    /* Once the server declares an assignment inactive, its incomplete coverage
     * is server-owned and eligible for reassignment. Remove the checkpoint and
     * all queued evidence in one WorkerState transaction so this executor cannot
     * resume or replay the dead assignment after a restart. */
    void discard_inactive_assignment(
        const keysearcher::StoredAssignment& assignment,
        std::string_view reason)
    {
        state_.clear_assignment();
        log_.warning(context_, "Discarded inactive assignment " +
                                   assignment.assignment_id + " because " +
                                   std::string(reason) +
                                   "; requesting fresh work.");
    }

    std::optional<keysearcher::StoredAssignment> request_assignment(
        const std::string& executor_path)
    {
        for (;;) {
            if (keysearcher::platform::shutdown_request() !=
                keysearcher::platform::ShutdownRequest::none) {
                return std::nullopt;
            }
            const std::optional<std::uint64_t> remaining_seconds =
                remaining_campaign_seconds();
            if (remaining_seconds && *remaining_seconds == 0U) {
                return std::nullopt;
            }
            const std::string request =
                keysearcher::worker_protocol::serialize_work_request(
                    remaining_seconds);
            const HttpResponse work = wait_for_control_plane([&](bool single_attempt) {
                return http_.post("request-work", executor_path + "/work", request,
                                  true, single_attempt);
            });
            require_status(work, 200, 201);
            if (work.status == 200) {
                return std::nullopt;
            }
            keysearcher::worker_protocol::Work decoded =
                keysearcher::worker_protocol::parse_work(work.body);
            if (std::holds_alternative<keysearcher::worker_protocol::Diagnostic>(
                    decoded)) {
                run_diagnostic(
                    executor_path,
                    std::get<keysearcher::worker_protocol::Diagnostic>(decoded));
                continue;
            }
            keysearcher::StoredAssignment assignment =
                std::get<keysearcher::StoredAssignment>(std::move(decoded));
            validate_assignment(assignment);
            state_.store_assignment(assignment);
            log_.status(
                context_, "Received assignment " + assignment.assignment_id +
                              ": " +
                              format_count(assignment.end_group -
                                           assignment.first_group) +
                              " fibre groups, " +
                              format_count(assignment.candidate_count) +
                              " candidates.");
            return assignment;
        }
    }

    /* Round a positive remainder down to whole seconds so the scheduler never
     * receives a more generous assignment budget than the process actually
     * has. A sub-second remainder is too short to lease another work unit. */
    std::optional<std::uint64_t> remaining_campaign_seconds() const
    {
        if (!campaign_deadline_) {
            return std::nullopt;
        }
        const auto remaining = *campaign_deadline_ -
                               std::chrono::steady_clock::now();
        if (remaining < std::chrono::seconds(1)) {
            return 0U;
        }
        return static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(remaining).count());
    }

    void run_diagnostic(
        const std::string& executor_path,
        const keysearcher::worker_protocol::Diagnostic& diagnostic)
    {
        const std::uint64_t group_count = diagnostic.end_group -
                                          diagnostic.first_group;
        log_.status(context_, "Running server-requested backend diagnostic " +
                                  diagnostic.diagnostic_id + ".");
        keysearcher::DelayedProgress progress(
            log_, context_, "Backend diagnostic " + diagnostic.diagnostic_id);
        std::optional<keysearcher::cmd05::Key> candidate;
        keysearcher::SearchResult result{};
        {
            BackendOperationWatchdog watchdog(
                log_, context_,
                "Backend diagnostic " + diagnostic.diagnostic_id);
            result = backend_.search(
                diagnostic.first_group, diagnostic.end_group,
                diagnostic.target,
                [&candidate, &watchdog](const keysearcher::cmd05::Key& found) {
                    watchdog.progress();
                    if (!candidate) {
                        candidate = found;
                    }
                },
                DiagnosticProgressReporter(progress, watchdog, group_count));
        }
        progress.complete();
        if (result.candidates_tested != diagnostic.candidate_count) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend did not complete its diagnostic");
        }

        const std::string evidence =
            keysearcher::worker_protocol::serialize_diagnostic_result(
                diagnostic.configuration_generation, candidate);
        const HttpResponse completion = wait_for_control_plane([&](bool single_attempt) {
            return http_.post(
                "diagnostic:" + diagnostic.diagnostic_id + ":" +
                    std::to_string(diagnostic.configuration_generation),
                executor_path + "/diagnostics/" + diagnostic.diagnostic_id,
                evidence, true, single_attempt);
        });
        require_status(completion, 200, 201);
        if (!keysearcher::worker_protocol::parse_diagnostic_passed(
                completion.body)) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend failed diagnostic " +
                                     diagnostic.diagnostic_id);
        }
        log_.status(context_, "Passed backend diagnostic " +
                                  diagnostic.diagnostic_id + ".");
    }

    // Backend callbacks checkpoint only complete fibres before observing the
    // second-signal abandonment request.
    static void validate_assignment(
        const keysearcher::StoredAssignment& assignment)
    {
        if (assignment.first_group >= assignment.end_group) {
            throw std::runtime_error("stored assignment has an empty group range");
        }
        if (!looks_like_uuid(assignment.assignment_id) ||
            !looks_like_uuid(assignment.work_unit_id) ||
            (!assignment.campaign_id.empty() &&
             !looks_like_uuid(assignment.campaign_id)) ||
            assignment.campaign_version == 0U ||
            assignment.generator_version !=
                keysearcher::worker_protocol::kSupportedGeneratorVersion) {
            throw std::runtime_error(
                "stored assignment has unsupported campaign metadata");
        }
        if (assignment.heartbeat_interval_seconds <
                keysearcher::worker_protocol::kMinimumHeartbeatIntervalSeconds ||
            assignment.heartbeat_interval_seconds >
                keysearcher::worker_protocol::kMaximumHeartbeatIntervalSeconds) {
            throw std::runtime_error(
                "stored assignment has an invalid heartbeat interval");
        }
        const std::uint64_t group_count = assignment.end_group -
                                          assignment.first_group;
        if (assignment.groups_completed > group_count ||
            keysearcher::cmd05::candidate_count(assignment.first_group,
                                                assignment.end_group) !=
                assignment.candidate_count ||
            keysearcher::cmd05::candidate_count(
                assignment.first_group,
                assignment.first_group + assignment.groups_completed) !=
                assignment.candidates_tested) {
            throw std::runtime_error("stored assignment is internally inconsistent");
        }
    }

    void report_candidate(BackendOperationWatchdog* watchdog,
                          const keysearcher::cmd05::Key& key)
    {
        const std::string candidate = hex_key(key);
        const bool inserted = state_.persist_candidate(
            current_assignment_->assignment_id, candidate,
            assignment_path(*current_assignment_) + "/candidates",
            keysearcher::worker_protocol::serialize_candidate(key), uuid_v4());
        watchdog->progress();
        if (inserted) {
            ++active_candidates_found_;
            log_.status(context_, "Retained candidate " + candidate +
                                      " pending server acknowledgement.");
        }
        if (reconnect_.attempt_permitted(
                keysearcher::ReconnectPolicy::Clock::now())) {
            static_cast<void>(
                submit_pending_evidence_once(*current_assignment_, false, 1U));
        }
    }

    void report_progress(BackendOperationWatchdog* watchdog,
                         std::uint64_t newly_completed_groups)
    {
        const std::uint64_t total_groups = resume_groups_ + newly_completed_groups;
        const std::uint64_t newly_tested = keysearcher::cmd05::candidate_count(
            current_assignment_->first_group + resume_groups_,
            current_assignment_->first_group + total_groups);
        const auto now = std::chrono::steady_clock::now();
        state_.checkpoint(
            total_groups, resume_candidates_ + newly_tested,
            active_candidates_found_,
            total_elapsed_milliseconds(now - assignment_started_));
        watchdog->progress();
        active_candidates_tested_ = resume_candidates_ + newly_tested;
        active_groups_completed_ = total_groups;
        abandon_if_requested();

        if (now >= next_operator_progress_) {
            report_operator_progress(now);
            next_operator_progress_ = now + kOperatorProgressInterval;
        }
        report_heartbeat_if_due(total_groups, now);
    }

    void maintain_assignment_during_pacing(BackendOperationWatchdog* watchdog)
    {
        watchdog->progress();
        abandon_if_requested();
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_operator_progress_) {
            report_operator_progress(now);
            next_operator_progress_ = now + kOperatorProgressInterval;
        }
        report_heartbeat_if_due(active_groups_completed_, now);
    }

    void report_heartbeat_if_due(
        std::uint64_t total_groups,
        std::chrono::steady_clock::time_point now)
    {
        if (now < next_heartbeat_) {
            return;
        }
        const std::string body =
            keysearcher::worker_protocol::serialize_heartbeat(total_groups);
        state_.store_latest_heartbeat(
            current_assignment_->assignment_id,
            assignment_path(*current_assignment_) + "/heartbeat", body, uuid_v4());
        if (reconnect_.attempt_permitted(
                keysearcher::ReconnectPolicy::Clock::now())) {
            static_cast<void>(
                submit_pending_evidence_once(*current_assignment_, false, 1U));
        }
        next_heartbeat_ = now + std::chrono::seconds(
                                    current_assignment_->heartbeat_interval_seconds);
    }

    void report_operator_progress(std::chrono::steady_clock::time_point now)
    {
        const std::uint64_t candidate_count = current_assignment_->candidate_count;
        const long double completion = candidate_count == 0U
            ? 0.0L
            : static_cast<long double>(active_candidates_tested_) * 100.0L /
                  static_cast<long double>(candidate_count);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - assignment_started_);
        const std::uint64_t newly_tested = active_candidates_tested_ -
                                           resume_candidates_;
        const std::uint64_t rate = elapsed.count() <= 0
            ? 0U
            : average_rate(newly_tested,
                           static_cast<std::uint64_t>(elapsed.count()));
        std::ostringstream message;
        message << "Assignment " << current_assignment_->assignment_id << ": "
                << std::fixed << std::setprecision(1)
                << static_cast<double>(completion) << "% complete ("
                << format_count(active_candidates_tested_) << " of "
                << format_count(candidate_count) << " candidates; "
                << format_count(rate) << " candidates/s)";
        try {
            const std::optional<keysearcher::GpuTelemetry> telemetry =
                backend_.gpu_telemetry();
            if (telemetry) {
                message << "; GPU telemetry: "
                        << format_gpu_telemetry(*telemetry);
            }
        } catch (const std::exception& error) {
            if (!telemetry_warning_reported_) {
                log_.warning(context_, "Could not read GPU telemetry: " +
                                           std::string(error.what()));
                telemetry_warning_reported_ = true;
            }
        }
        message << '.';
        log_.status(context_, message.str());
    }

    keysearcher::WorkerIdentity identity_;
    HttpClient http_;
    keysearcher::WorkerState& state_;
    const keysearcher::SearchBackend& backend_;
    keysearcher::OperatorLog& log_;
    std::string context_;
    std::optional<std::chrono::steady_clock::time_point> campaign_deadline_;
    const keysearcher::StoredAssignment* current_assignment_ = nullptr;
    std::uint64_t resume_groups_ = 0;
    std::uint64_t resume_candidates_ = 0;
    std::uint64_t resume_elapsed_ms_ = 0;
    std::uint64_t active_candidates_found_ = 0;
    std::uint64_t active_candidates_tested_ = 0;
    std::uint64_t active_groups_completed_ = 0;
    std::chrono::steady_clock::time_point next_heartbeat_{};
    static constexpr std::chrono::seconds kOperatorProgressInterval{30};
    std::chrono::steady_clock::time_point assignment_started_{};
    std::chrono::steady_clock::time_point next_operator_progress_{};
    bool idle_ = false;
    keysearcher::ReconnectPolicy reconnect_;
    std::chrono::milliseconds last_logged_reconnect_delay_{};
    bool telemetry_warning_reported_ = false;
};



CampaignWorker::CampaignWorker(
    std::string server, WorkerIdentity identity, WorkerState& state,
    const SearchBackend& backend, OperatorLog& log, std::string context,
    std::optional<std::chrono::steady_clock::time_point> campaign_deadline)
    : impl_(std::make_unique<Impl>(
          std::move(server), std::move(identity), state, backend, log,
          std::move(context), campaign_deadline))
{
}

CampaignWorker::~CampaignWorker() = default;

void CampaignWorker::register_worker(std::string_view hardware_model)
{
    impl_->register_worker(hardware_model);
}

std::optional<std::string> CampaignWorker::request_profile_path()
{
    return impl_->request_profile_path();
}

void CampaignWorker::report_benchmark(
    std::string_view display_name,
    std::optional<std::uint64_t> measured_rate)
{
    impl_->report_benchmark(display_name, measured_rate);
}

void CampaignWorker::replay_deferred_reports()
{
    impl_->replay_deferred_reports();
}

CampaignWorker::AssignmentResult CampaignWorker::run_assignment()
{
    return impl_->run_assignment();
}

}  // namespace keysearcher::worker
