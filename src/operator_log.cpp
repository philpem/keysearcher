/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Line-oriented implementation of the worker's operator log. Rejecting line
 * breaks keeps every message an atomic record in terminals and service logs.
 */
#include "operator_log.hpp"

#include <ostream>
#include <string>

namespace keysearcher {
namespace {

std::string single_line(std::string_view value)
{
    std::string output(value);
    for (char& character : output) {
        if (character == '\r' || character == '\n') {
            character = ' ';
        }
    }
    return output;
}

}  // namespace

OperatorLog::OperatorLog(std::ostream& output) : output_(output) {}

void OperatorLog::status(std::string_view message)
{
    write({}, {}, message);
}

void OperatorLog::status(std::string_view context, std::string_view message)
{
    write(context, {}, message);
}

void OperatorLog::warning(std::string_view message)
{
    write({}, "Warning: ", message);
}

void OperatorLog::warning(std::string_view context, std::string_view message)
{
    write(context, "Warning: ", message);
}

void OperatorLog::error(std::string_view message)
{
    write({}, "Error: ", message);
}

void OperatorLog::error(std::string_view context, std::string_view message)
{
    write(context, "Error: ", message);
}

void OperatorLog::write(std::string_view context, std::string_view severity,
                        std::string_view message)
{
    const std::string safe_context = single_line(context);
    const std::string safe_message = single_line(message);
    std::lock_guard<std::mutex> lock(mutex_);
    if (!safe_context.empty()) {
        output_ << '[' << safe_context << "] ";
    }
    output_ << severity << safe_message << '\n' << std::flush;
}

}  // namespace keysearcher
