/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "performance_log.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

int main()
{
    const keysearcher::worker::PerformanceSummary summary =
        keysearcher::worker::summarize_performance_rates(
            std::vector<std::uint64_t>{30U, 10U, 40U, 20U, 50U});
    if (summary.minimum != 10U || summary.median != 30U ||
        summary.mean != 30U || summary.maximum != 50U) {
        std::cerr << "performance summary is incorrect\n";
        return EXIT_FAILURE;
    }
    const keysearcher::worker::PerformanceSummary even_summary =
        keysearcher::worker::summarize_performance_rates(
            std::vector<std::uint64_t>{10U, 20U, 30U, 40U});
    if (even_summary.median != 25U || even_summary.mean != 25U) {
        std::cerr << "even performance summary is incorrect\n";
        return EXIT_FAILURE;
    }
    const keysearcher::worker::PerformanceComparisonSummary comparison =
        keysearcher::worker::summarize_performance_comparisons(
            std::vector<double>{1.0, 3.0, 2.0});
    if (comparison.minimum_percent != 1.0 ||
        comparison.median_percent != 2.0 ||
        comparison.mean_percent != 2.0 ||
        comparison.maximum_percent != 3.0 ||
        std::abs(comparison.standard_deviation_percent - 1.0) > 0.000001) {
        std::cerr << "performance comparison summary is incorrect\n";
        return EXIT_FAILURE;
    }
    const std::vector<std::size_t> forward =
        keysearcher::worker::balanced_performance_order(4U, 0U);
    const std::vector<std::size_t> reverse =
        keysearcher::worker::balanced_performance_order(4U, 1U);
    const std::vector<std::size_t> rotated =
        keysearcher::worker::balanced_performance_order(4U, 2U);
    if (forward != std::vector<std::size_t>{0U, 1U, 2U, 3U} ||
        reverse != std::vector<std::size_t>{3U, 2U, 1U, 0U} ||
        rotated != std::vector<std::size_t>{1U, 2U, 3U, 0U}) {
        std::cerr << "balanced performance order is incorrect\n";
        return EXIT_FAILURE;
    }
    std::ostringstream output;
    keysearcher::worker::write_performance_log_field(
        output, "device.0.model", "RX=7800 XT\nRDNA3");
    keysearcher::worker::write_performance_log_field(
        output, "device.0.rate", UINT64_C(29150000));
    keysearcher::worker::write_performance_log_field(
        output, "device.0.temperature_celsius", 70.125);
    if (output.str() !=
        "device.0.model=RX 7800 XT RDNA3\n"
        "device.0.rate=29150000\n"
        "device.0.temperature_celsius=70.125\n") {
        std::cerr << "performance log record escaping is incorrect\n";
        return EXIT_FAILURE;
    }
    bool rejected_empty = false;
    try {
        static_cast<void>(keysearcher::worker::summarize_performance_rates({}));
    } catch (const std::invalid_argument&) {
        rejected_empty = true;
    }
    if (!rejected_empty) {
        std::cerr << "empty performance sample set was accepted\n";
        return EXIT_FAILURE;
    }
    bool rejected_empty_order = false;
    try {
        static_cast<void>(
            keysearcher::worker::balanced_performance_order(0U, 0U));
    } catch (const std::invalid_argument&) {
        rejected_empty_order = true;
    }
    if (!rejected_empty_order) {
        std::cerr << "empty balanced performance order was accepted\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
