/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "performance_log.hpp"

#include <algorithm>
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
        throw std::runtime_error("write HIP performance log");
    }
}

void write_performance_log_field(
    std::ostream& output, std::string_view key, std::uint64_t value)
{
    output << key << '=' << value << '\n' << std::flush;
    if (!output) {
        throw std::runtime_error("write HIP performance log");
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
        throw std::runtime_error("write HIP performance log");
    }
}

}  // namespace keysearcher::worker
