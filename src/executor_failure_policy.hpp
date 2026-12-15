/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Consecutive executor-failure policy. Campaign orchestration supplies the
 * mechanism for rebuilding a backend or restarting the process; this class is
 * the single authority for when repeated failures cross that boundary.
 */
#ifndef KEYSEARCHER_EXECUTOR_FAILURE_POLICY_HPP
#define KEYSEARCHER_EXECUTOR_FAILURE_POLICY_HPP

namespace keysearcher::worker {

enum class ExecutorFailureAction {
    restart_executor,
    restart_process,
};

class ExecutorFailurePolicy {
public:
    static constexpr unsigned maximum_consecutive_failures = 3U;

    /* A completed assignment proves that the replacement backend sustained
     * useful work, so a later failure begins a new consecutive-failure run. */
    void record_completed_assignment() noexcept;
    ExecutorFailureAction record_failure() noexcept;
    unsigned consecutive_failures() const noexcept;

private:
    unsigned consecutive_failures_ = 0U;
};

}  // namespace keysearcher::worker

#endif
