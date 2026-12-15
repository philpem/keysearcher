/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small presentation helpers shared by the worker's operator-facing modules.
 */
#ifndef KEYSEARCHER_WORKER_FORMAT_HPP
#define KEYSEARCHER_WORKER_FORMAT_HPP

#include <cstdint>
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

}  // namespace keysearcher::worker

#endif
