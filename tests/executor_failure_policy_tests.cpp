/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Verifies executor restart escalation and the completed-work stability
 * boundary independently of backend and network timing.
 */
#include "executor_failure_policy.hpp"

#include <iostream>

int main()
{
    using keysearcher::worker::ExecutorFailureAction;
    using keysearcher::worker::ExecutorFailurePolicy;

    ExecutorFailurePolicy policy;
    for (unsigned failure = 1U;
         failure < ExecutorFailurePolicy::maximum_consecutive_failures;
         ++failure) {
        if (policy.record_failure() !=
                ExecutorFailureAction::restart_executor ||
            policy.consecutive_failures() != failure) {
            std::cerr << "executor failure escalated before the retry limit\n";
            return 1;
        }
    }
    if (policy.record_failure() != ExecutorFailureAction::restart_process ||
        policy.consecutive_failures() !=
            ExecutorFailurePolicy::maximum_consecutive_failures) {
        std::cerr << "third consecutive failure did not restart the process\n";
        return 1;
    }
    if (policy.record_failure() != ExecutorFailureAction::restart_process ||
        policy.consecutive_failures() !=
            ExecutorFailurePolicy::maximum_consecutive_failures) {
        std::cerr << "failure count did not remain safely saturated\n";
        return 1;
    }

    policy.record_completed_assignment();
    if (policy.consecutive_failures() != 0U ||
        policy.record_failure() != ExecutorFailureAction::restart_executor) {
        std::cerr << "completed work did not reset consecutive failures\n";
        return 1;
    }
    return 0;
}
