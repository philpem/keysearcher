/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Delayed percentage reporting for startup operations. Fast operations remain
 * quiet; a slow operation emits periodic, line-oriented heartbeats suitable
 * for both terminals and service logs. Percentages are supplied by the caller
 * from completed work and are never estimated from elapsed time.
 */
#ifndef KEYSEARCHER_DELAYED_PROGRESS_HPP
#define KEYSEARCHER_DELAYED_PROGRESS_HPP

#include <chrono>
#include <condition_variable>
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
    void update(unsigned completed, unsigned total);

    /* Mark successful completion. If reporting became visible, this emits the
     * final 100% line before returning. */
    void complete();

private:
    void run();
    void write_progress(unsigned percentage, unsigned completed,
                        unsigned total,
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
    unsigned completed_ = 0U;
    unsigned total_ = 0U;
    unsigned last_reported_percentage_ = 0U;
    bool visible_ = false;
    bool stopped_ = false;
};

}  // namespace keysearcher

#endif
