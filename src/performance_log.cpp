/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "performance_log.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <stdexcept>
#include <string>

namespace keysearcher::worker {

PerformanceSummary summarize_performance_rates(
    const std::vector<std::uint64_t>& rates)
{
    if (rates.empty()) {
        throw std::invalid_argument(
            "performance summary requires at least one sample");
    }
    std::vector<std::uint64_t> sorted = rates;
    std::sort(sorted.begin(), sorted.end());
    std::uint64_t quotient_sum = 0U;
    std::uint64_t remainder_sum = 0U;
    const std::uint64_t count = sorted.size();
    for (const std::uint64_t rate : sorted) {
        quotient_sum += rate / count;
        remainder_sum += rate % count;
    }
    const std::size_t upper_middle = sorted.size() / 2U;
    const std::uint64_t median = sorted.size() % 2U == 0U
        ? sorted[upper_middle - 1U] +
              (sorted[upper_middle] - sorted[upper_middle - 1U]) / 2U
        : sorted[upper_middle];
    return PerformanceSummary{
        sorted.front(), median, quotient_sum + remainder_sum / count,
        sorted.back()};
}

PerformanceComparisonSummary summarize_performance_comparisons(
    const std::vector<double>& improvement_percentages)
{
    if (improvement_percentages.empty()) {
        throw std::invalid_argument(
            "performance comparison requires at least one sample");
    }
    std::vector<double> sorted = improvement_percentages;
    for (const double value : sorted) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument(
                "performance comparison sample must be finite");
        }
    }
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (const double value : sorted) {
        sum += value;
    }
    const double mean = sum / static_cast<double>(sorted.size());
    const std::size_t upper_middle = sorted.size() / 2U;
    const double median = sorted.size() % 2U == 0U
        ? (sorted[upper_middle - 1U] + sorted[upper_middle]) / 2.0
        : sorted[upper_middle];
    double squared_difference_sum = 0.0;
    for (const double value : sorted) {
        const double difference = value - mean;
        squared_difference_sum += difference * difference;
    }
    const double standard_deviation = sorted.size() > 1U
        ? std::sqrt(
              squared_difference_sum /
              static_cast<double>(sorted.size() - 1U))
        : 0.0;
    return PerformanceComparisonSummary{
        sorted.front(), median, mean, sorted.back(), standard_deviation};
}

std::vector<std::size_t> balanced_performance_order(
    std::size_t variant_count, std::size_t round)
{
    if (variant_count == 0U) {
        throw std::invalid_argument(
            "balanced performance order requires at least one variant");
    }
    const std::size_t rotation = (round / 2U) % variant_count;
    const bool reverse = round % 2U != 0U;
    std::vector<std::size_t> order;
    order.reserve(variant_count);
    for (std::size_t position = 0U; position < variant_count; ++position) {
        const std::size_t offset = reverse
            ? variant_count - 1U - position : position;
        order.push_back((rotation + offset) % variant_count);
    }
    return order;
}

void write_performance_log_field(
    std::ostream& output, std::string_view key, std::string_view value)
{
    std::string safe_value(value);
    for (char& character : safe_value) {
        const unsigned char byte = static_cast<unsigned char>(character);
        if (byte < 0x20U || byte == 0x7fU || character == '=') {
            character = ' ';
        }
    }
    output << key << '=' << safe_value << '\n' << std::flush;
    if (!output) {
        throw std::runtime_error("write GPU performance log");
    }
}

void write_performance_log_field(
    std::ostream& output, std::string_view key, std::uint64_t value)
{
    output << key << '=' << value << '\n' << std::flush;
    if (!output) {
        throw std::runtime_error("write GPU performance log");
    }
}

void write_performance_log_field(
    std::ostream& output, std::string_view key, double value)
{
    const std::ios_base::fmtflags flags = output.flags();
    const std::streamsize precision = output.precision();
    output << key << '=' << std::fixed << std::setprecision(3) << value << '\n'
           << std::flush;
    output.flags(flags);
    output.precision(precision);
    if (!output) {
        throw std::runtime_error("write GPU performance log");
    }
}

}  // namespace keysearcher::worker
