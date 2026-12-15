/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Threaded implementation of delayed startup progress reporting. The worker
 * thread owns only presentation timing; callers remain authoritative for the
 * completed and total work values used to calculate percentages.
 */
#include "delayed_progress.hpp"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace keysearcher {
namespace {

unsigned percentage(unsigned completed, unsigned total)
{
    return static_cast<unsigned>(
        static_cast<unsigned long long>(completed) * 100ULL / total);
}

}  // namespace

DelayedProgress::DelayedProgress(OperatorLog& log, std::string context,
                                 std::string operation,
                                 Duration display_delay,
                                 Duration heartbeat_interval)
    : log_(log), context_(std::move(context)),
      operation_(std::move(operation)),
      display_delay_(display_delay),
      heartbeat_interval_(heartbeat_interval),
      started_(std::chrono::steady_clock::now())
{
    if (display_delay_ < Duration::zero() ||
        heartbeat_interval_ <= Duration::zero()) {
        throw std::invalid_argument(
            "progress display delay must be non-negative and heartbeat "
            "interval must be positive");
    }
    reporter_ = std::thread(&DelayedProgress::run, this);
}

DelayedProgress::~DelayedProgress()
{
    stop(false);
}

void DelayedProgress::update(unsigned completed, unsigned total)
{
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopped_) {
        throw std::logic_error("cannot update completed progress reporting");
    }
    if (total == 0U || completed > total || completed < completed_ ||
        (total_ != 0U && total != total_)) {
        throw std::invalid_argument(
            "progress must be monotonic within a fixed non-zero total");
    }
    completed_ = completed;
    total_ = total;
    changed_.notify_all();
}

void DelayedProgress::complete()
{
    stop(true);
}

void DelayedProgress::run()
{
    std::unique_lock<std::mutex> lock(mutex_);
    if (changed_.wait_for(lock, display_delay_, [this] { return stopped_; })) {
        return;
    }

    visible_ = true;
    unsigned observed_completed = completed_;
    for (;;) {
        const unsigned current_percentage =
            total_ == 0U ? 0U : percentage(completed_, total_);
        const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - started_);
        const unsigned current_completed = completed_;
        const unsigned current_total = total_;
        lock.unlock();
        write_progress(current_percentage, current_completed, current_total,
                       elapsed);
        lock.lock();
        last_reported_percentage_ = current_percentage;

        changed_.wait_for(lock, heartbeat_interval_, [this, observed_completed] {
            return stopped_ || completed_ != observed_completed;
        });
        if (stopped_) {
            return;
        }
        observed_completed = completed_;
    }
}

void DelayedProgress::write_progress(unsigned current_percentage,
                                     unsigned completed, unsigned total,
                                     std::chrono::seconds elapsed)
{
    std::ostringstream line;
    line << operation_ << ": " << current_percentage << "% complete (";
    if (total != 0U) {
        line << completed << " of " << total << " steps; ";
    }
    line << elapsed.count() << "s elapsed).";
    log_.status(context_, line.str());
}

void DelayedProgress::stop(bool completed)
{
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (stopped_) {
            return;
        }
        stopped_ = true;
        changed_.notify_all();
    }
    if (reporter_.joinable()) {
        reporter_.join();
    }
    if (completed) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (visible_ && last_reported_percentage_ != 100U) {
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - started_);
            write_progress(100U, total_, total_, elapsed);
            last_reported_percentage_ = 100U;
        }
    }
}

}  // namespace keysearcher
