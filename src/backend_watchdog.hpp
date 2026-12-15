/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Liveness supervision for synchronous backend operations. Search backends
 * cannot be cancelled portably once a vendor runtime or driver call wedges.
 * The watchdog therefore gives peer executors a bounded abandonment window,
 * then terminates the process so its service manager can reconstruct all
 * backend and driver state.
 */
#ifndef KEYSEARCHER_BACKEND_WATCHDOG_HPP
#define KEYSEARCHER_BACKEND_WATCHDOG_HPP

#include "operator_log.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace keysearcher::worker {

class BackendOperationWatchdog {
public:
    using Duration = std::chrono::milliseconds;
    using TerminationAction = std::function<void()>;

    /* The default timeout exceeds the documented 15-minute assignment target.
     * A stall is irreversible because a wedged backend thread cannot be joined
     * safely; destruction waits for the watchdog to terminate the process. */
    BackendOperationWatchdog(OperatorLog& log, std::string context,
                             std::string operation);

    /* Explicit timing and termination are exposed for bounded unit tests. The
     * production constructor always uses process termination. */
    BackendOperationWatchdog(OperatorLog& log, std::string context,
                             std::string operation, Duration stall_timeout,
                             Duration abandonment_grace,
                             TerminationAction termination_action);
    ~BackendOperationWatchdog();

    BackendOperationWatchdog(const BackendOperationWatchdog&) = delete;
    BackendOperationWatchdog& operator=(const BackendOperationWatchdog&) = delete;

    /* Reset the stall deadline after durable or diagnostic backend progress. */
    void progress();

private:
    void run();

    OperatorLog& log_;
    const std::string context_;
    const std::string operation_;
    const Duration stall_timeout_;
    const Duration abandonment_grace_;
    const TerminationAction termination_action_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::thread supervisor_;
    std::chrono::steady_clock::time_point last_progress_;
    std::uint64_t progress_generation_ = 0U;
    bool stopped_ = false;
};

}  // namespace keysearcher::worker

#endif
