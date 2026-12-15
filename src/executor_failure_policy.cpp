/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small state machine for executor recovery escalation.
 */
#include "executor_failure_policy.hpp"

namespace keysearcher::worker {

void ExecutorFailurePolicy::record_completed_assignment() noexcept
{
    consecutive_failures_ = 0U;
}

ExecutorFailureAction ExecutorFailurePolicy::record_failure() noexcept
{
    if (consecutive_failures_ < maximum_consecutive_failures) {
        ++consecutive_failures_;
    }
    return consecutive_failures_ < maximum_consecutive_failures
        ? ExecutorFailureAction::restart_executor
        : ExecutorFailureAction::restart_process;
}

unsigned ExecutorFailurePolicy::consecutive_failures() const noexcept
{
    return consecutive_failures_;
}

}  // namespace keysearcher::worker
