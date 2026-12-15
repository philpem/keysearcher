/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Delayed percentage reporting for startup operations. Fast operations remain
 * quiet; a slow operation emits periodic, line-oriented heartbeats suitable
 * for both terminals and service logs. Exact work supplied by the caller is
 * shown as a percentage; an operation without a work total is identified as
 * still running rather than presenting an invented percentage.
 */
#ifndef KEYSEARCHER_DELAYED_PROGRESS_HPP
#define KEYSEARCHER_DELAYED_PROGRESS_HPP

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iosfwd>
#include <mutex>
#include <string>
#include <thread>

#include "operator_log.hpp"

namespace keysearcher {

class DelayedProgress {
public:
    using Duration = std::chrono::milliseconds;

    DelayedProgress(OperatorLog& log, std::string context,
                    std::string operation,
                    Duration display_delay = std::chrono::seconds(3),
                    Duration heartbeat_interval = std::chrono::seconds(5));
    ~DelayedProgress();

    DelayedProgress(const DelayedProgress&) = delete;
    DelayedProgress& operator=(const DelayedProgress&) = delete;

    /* Record exact completed work. Values must be monotonic and bounded by a
     * non-zero total which remains unchanged for the operation. */
    void update(std::uint64_t completed, std::uint64_t total);

    /* Mark successful completion. If reporting became visible, this emits a
     * final 100% line for exact work or a plain completion line otherwise. */
    void complete();

private:
    void run();
    void write_progress(unsigned percentage, std::uint64_t completed,
                        std::uint64_t total,
                        std::chrono::seconds elapsed);
    void stop(bool completed);

    OperatorLog& log_;
    const std::string context_;
    const std::string operation_;
    const Duration display_delay_;
    const Duration heartbeat_interval_;
    const std::chrono::steady_clock::time_point started_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::thread reporter_;
    std::uint64_t completed_ = 0U;
    std::uint64_t total_ = 0U;
    unsigned last_reported_percentage_ = 0U;
    bool visible_ = false;
    bool stopped_ = false;
};

}  // namespace keysearcher

#endif
