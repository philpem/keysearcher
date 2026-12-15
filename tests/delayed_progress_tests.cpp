/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Behaviour tests for delayed startup progress. They verify that fast work is
 * silent and that visible reporting uses caller-supplied percentages followed
 * by an explicit successful completion.
 */
#include "delayed_progress.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

namespace {

bool fast_operation_is_silent()
{
    std::ostringstream output;
    keysearcher::DelayedProgress progress(
        output, "Fast operation", std::chrono::seconds(1),
        std::chrono::seconds(1));
    progress.update(1U, 1U);
    progress.complete();
    if (!output.str().empty()) {
        std::cerr << "fast progress unexpectedly produced output: "
                  << output.str();
        return false;
    }
    return true;
}

bool slow_operation_reports_exact_progress()
{
    std::ostringstream output;
    keysearcher::DelayedProgress progress(
        output, "Startup diagnostics", std::chrono::milliseconds::zero(),
        std::chrono::seconds(1));
    progress.update(1U, 4U);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    progress.complete();

    const std::string report = output.str();
    if (report.find("Startup diagnostics: 25% complete") == std::string::npos ||
        report.find("Startup diagnostics: 100% complete") == std::string::npos) {
        std::cerr << "slow progress report is incomplete: " << report;
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    return fast_operation_is_silent() && slow_operation_reports_exact_progress()
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}
