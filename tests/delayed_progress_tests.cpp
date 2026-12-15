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
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

namespace {

bool fast_operation_is_silent()
{
    std::ostringstream output;
    keysearcher::OperatorLog log(output);
    keysearcher::DelayedProgress progress(
        log, "CPU", "Fast operation", std::chrono::seconds(1),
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
    keysearcher::OperatorLog log(output);
    keysearcher::DelayedProgress progress(
        log, "Host CPU", "Startup diagnostics",
        std::chrono::milliseconds::zero(),
        std::chrono::seconds(1));
    progress.update(1U, 4U);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    progress.complete();

    const std::string report = output.str();
    if (report.find("[Host CPU] Startup diagnostics: 25% complete") ==
            std::string::npos ||
        report.find("[Host CPU] Startup diagnostics: 100% complete") ==
            std::string::npos) {
        std::cerr << "slow progress report is incomplete: " << report;
        return false;
    }
    return true;
}

bool indeterminate_operation_does_not_claim_zero_percent()
{
    std::ostringstream output;
    keysearcher::OperatorLog log(output);
    keysearcher::DelayedProgress progress(
        log, "Host CPU", "Benchmarking", std::chrono::milliseconds::zero(),
        std::chrono::seconds(1));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    progress.complete();

    const std::string report = output.str();
    if (report.find("Benchmarking: still running") == std::string::npos ||
        report.find("Benchmarking: complete") == std::string::npos ||
        report.find("0% complete") != std::string::npos) {
        std::cerr << "indeterminate progress was misleading: " << report;
        return false;
    }
    return true;
}

bool operator_log_formats_severity_and_context()
{
    std::ostringstream output;
    keysearcher::OperatorLog log(output);
    log.status("Ready");
    log.warning("GPU", "driver unavailable; continuing without this device");
    log.error("cannot open\nstate database");
    const std::string expected =
        "Ready\n"
        "[GPU] Warning: driver unavailable; continuing without this device\n"
        "Error: cannot open state database\n";
    if (output.str() != expected) {
        std::cerr << "operator log formatting is incorrect: " << output.str();
        return false;
    }
    return true;
}

void write_test_messages(keysearcher::OperatorLog& log,
                         const std::string& context)
{
    for (unsigned index = 0U; index < 100U; ++index) {
        log.status(context, "message " + std::to_string(index));
    }
}

bool operator_log_serializes_concurrent_writers()
{
    std::ostringstream output;
    keysearcher::OperatorLog log(output);
    std::thread first(write_test_messages, std::ref(log), "CPU");
    std::thread second(write_test_messages, std::ref(log), "GPU");
    first.join();
    second.join();

    std::istringstream lines(output.str());
    std::string line;
    unsigned count = 0U;
    while (std::getline(lines, line)) {
        const bool cpu_line = line.rfind("[CPU] message ", 0U) == 0U;
        const bool gpu_line = line.rfind("[GPU] message ", 0U) == 0U;
        if (!cpu_line && !gpu_line) {
            std::cerr << "concurrent operator-log line was interleaved: "
                      << line << '\n';
            return false;
        }
        ++count;
    }
    if (count != 200U) {
        std::cerr << "concurrent operator log lost messages: " << count << '\n';
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    return fast_operation_is_silent() && slow_operation_reports_exact_progress() &&
                   indeterminate_operation_does_not_claim_zero_percent() &&
                   operator_log_formats_severity_and_context() &&
                   operator_log_serializes_concurrent_writers()
        ? EXIT_SUCCESS
        : EXIT_FAILURE;
}
