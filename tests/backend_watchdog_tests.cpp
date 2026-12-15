/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Bounded liveness tests for backend supervision. The injected termination
 * action observes escalation without ending the test process.
 */
#include "backend_watchdog.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <sstream>
#include <thread>

int main()
{
    using namespace std::chrono_literals;

    std::ostringstream output;
    keysearcher::OperatorLog log(output);
    std::promise<void> terminated;
    std::future<void> termination = terminated.get_future();
    std::atomic<bool> termination_recorded{false};
    {
        keysearcher::worker::BackendOperationWatchdog watchdog(
            log, "test backend", "test operation", 500ms, 10ms,
            [&terminated, &termination_recorded] {
                if (!termination_recorded.exchange(true)) {
                    terminated.set_value();
                }
            });
        std::this_thread::sleep_for(100ms);
        watchdog.progress();
        if (termination.wait_for(350ms) != std::future_status::timeout) {
            std::cerr << "watchdog ignored progress before its deadline\n";
            return EXIT_FAILURE;
        }
        if (termination.wait_for(300ms) != std::future_status::ready) {
            std::cerr << "watchdog did not escalate a stalled operation\n";
            return EXIT_FAILURE;
        }
    }

    const std::string messages = output.str();
    if (messages.find("test operation made no progress") == std::string::npos ||
        messages.find("service-manager restart") == std::string::npos) {
        std::cerr << "watchdog diagnostics omitted the operation or restart\n";
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher backend watchdog tests passed\n";
    return EXIT_SUCCESS;
}
