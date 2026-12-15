/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Backend-operation watchdog implementation. OperatorLog flushes every record,
 * so the reason for a forced restart reaches terminal and service logs before
 * std::_Exit bypasses normal process unwinding.
 */
#include "backend_watchdog.hpp"

#include "platform.hpp"

#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace keysearcher::worker {
namespace {

constexpr auto kDefaultStallTimeout = std::chrono::minutes(30);
constexpr auto kDefaultAbandonmentGrace = std::chrono::seconds(30);

std::string format_duration(BackendOperationWatchdog::Duration duration)
{
    const auto minutes = std::chrono::duration_cast<std::chrono::minutes>(duration);
    if (duration == minutes) {
        return std::to_string(minutes.count()) +
               (minutes.count() == 1 ? " minute" : " minutes");
    }
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(duration);
    if (duration == seconds) {
        return std::to_string(seconds.count()) +
               (seconds.count() == 1 ? " second" : " seconds");
    }
    return std::to_string(duration.count()) + " milliseconds";
}

void terminate_for_service_restart()
{
    std::_Exit(EXIT_FAILURE);
}

}  // namespace

BackendOperationWatchdog::BackendOperationWatchdog(
    OperatorLog& log, std::string context, std::string operation)
    : BackendOperationWatchdog(
          log, std::move(context), std::move(operation),
          std::chrono::duration_cast<Duration>(kDefaultStallTimeout),
          std::chrono::duration_cast<Duration>(kDefaultAbandonmentGrace),
          terminate_for_service_restart)
{
}

BackendOperationWatchdog::BackendOperationWatchdog(
    OperatorLog& log, std::string context, std::string operation,
    Duration stall_timeout, Duration abandonment_grace,
    TerminationAction termination_action)
    : log_(log), context_(std::move(context)),
      operation_(std::move(operation)), stall_timeout_(stall_timeout),
      abandonment_grace_(abandonment_grace),
      termination_action_(std::move(termination_action)),
      last_progress_(std::chrono::steady_clock::now())
{
    if (stall_timeout_ <= Duration::zero()) {
        throw std::invalid_argument("backend watchdog timeout must be positive");
    }
    if (abandonment_grace_ < Duration::zero()) {
        throw std::invalid_argument(
            "backend watchdog abandonment grace must not be negative");
    }
    if (!termination_action_) {
        throw std::invalid_argument(
            "backend watchdog termination action must be present");
    }
    supervisor_ = std::thread(&BackendOperationWatchdog::run, this);
}

BackendOperationWatchdog::~BackendOperationWatchdog()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopped_ = true;
    }
    changed_.notify_all();
    supervisor_.join();
}

void BackendOperationWatchdog::progress()
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        last_progress_ = std::chrono::steady_clock::now();
        ++progress_generation_;
    }
    changed_.notify_all();
}

void BackendOperationWatchdog::run()
{
    std::unique_lock<std::mutex> lock(mutex_);
    std::uint64_t observed_generation = progress_generation_;
    while (!stopped_) {
        const auto deadline = last_progress_ + stall_timeout_;
        const bool changed = changed_.wait_until(
            lock, deadline, [this, observed_generation] {
                return stopped_ ||
                       progress_generation_ != observed_generation;
            });
        if (stopped_) {
            return;
        }
        if (changed) {
            observed_generation = progress_generation_;
            continue;
        }

        /* Once a backend has exceeded its liveness deadline, let no late return
         * reuse potentially corrupt driver state. Other executors receive time
         * to persist and release their assignments before forced termination. */
        lock.unlock();
        log_.error(
            context_, operation_ + " made no progress for " +
                          format_duration(stall_timeout_) +
                          "; abandoning active work before restarting the "
                          "process.");
        platform::request_shutdown(platform::ShutdownRequest::abandon);
        lock.lock();
        static_cast<void>(
            changed_.wait_for(lock, abandonment_grace_, [this] { return stopped_; }));
        lock.unlock();
        log_.error(context_,
                   "Backend watchdog is terminating the process for "
                   "service-manager restart.");
        termination_action_();
        return;
    }
}

}  // namespace keysearcher::worker
