/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small presentation helpers shared by the worker's operator-facing modules.
 */
#ifndef KEYSEARCHER_WORKER_FORMAT_HPP
#define KEYSEARCHER_WORKER_FORMAT_HPP

#include <keysearcher/search_backend.hpp>

#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace keysearcher::worker {

inline std::string format_count(std::uint64_t value)
{
    std::string formatted = std::to_string(value);
    for (std::size_t position = formatted.size(); position > 3U;
         position -= 3U) {
        formatted.insert(position - 3U, 1U, ',');
    }
    return formatted;
}

inline std::string format_gpu_telemetry(const GpuTelemetry& telemetry)
{
    std::ostringstream output;
    output << std::fixed << std::setprecision(1);
    bool has_field = false;
    if (telemetry.temperature_celsius) {
        output << *telemetry.temperature_celsius << " C";
        has_field = true;
    }
    if (telemetry.power_watts) {
        if (has_field) {
            output << ", ";
        }
        output << *telemetry.power_watts << " W";
        has_field = true;
    }
    if (telemetry.utilization_percent) {
        if (has_field) {
            output << ", ";
        }
        output << *telemetry.utilization_percent << "% utilization";
    }
    return output.str();
}

}  // namespace keysearcher::worker

#endif
