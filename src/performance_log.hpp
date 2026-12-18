/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small, deterministic helpers for offline performance-capture logs. The log
 * format is line-oriented so completed samples survive a later device or
 * process failure and remain easy to inspect without specialist tooling.
 */
#ifndef KEYSEARCHER_PERFORMANCE_LOG_HPP
#define KEYSEARCHER_PERFORMANCE_LOG_HPP

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string_view>
#include <vector>

namespace keysearcher::worker {

struct PerformanceSummary {
    std::uint64_t minimum;
    std::uint64_t median;
    std::uint64_t mean;
    std::uint64_t maximum;
};

struct PerformanceComparisonSummary {
    double minimum_percent;
    double median_percent;
    double mean_percent;
    double maximum_percent;
    double standard_deviation_percent;
};

PerformanceSummary summarize_performance_rates(
    const std::vector<std::uint64_t>& rates);
PerformanceComparisonSummary summarize_performance_comparisons(
    const std::vector<double>& improvement_percentages);

/* Rotate the starting variant after each forward/reverse pair. Over complete
 * pairs this gives every variant both early and late positions, preventing a
 * fixed enumeration order from becoming a temperature or clock bias. */
std::vector<std::size_t> balanced_performance_order(
    std::size_t variant_count, std::size_t round);

/* Write one key=value record and flush it immediately. Control characters and
 * '=' in external text are replaced with spaces so one value cannot create a
 * second record. Keys are compile-time policy and must already be valid. */
void write_performance_log_field(
    std::ostream& output, std::string_view key, std::string_view value);
void write_performance_log_field(
    std::ostream& output, std::string_view key, std::uint64_t value);
void write_performance_log_field(
    std::ostream& output, std::string_view key, double value);

}  // namespace keysearcher::worker

#endif
