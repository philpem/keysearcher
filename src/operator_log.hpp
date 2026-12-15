/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Synchronized human-facing worker output. Each call emits one complete line
 * to the diagnostic stream so concurrent executors cannot interleave text.
 * Machine-readable commands continue to own standard output directly.
 */
#ifndef KEYSEARCHER_OPERATOR_LOG_HPP
#define KEYSEARCHER_OPERATOR_LOG_HPP

#include <iosfwd>
#include <mutex>
#include <string_view>

namespace keysearcher {

class OperatorLog {
public:
    explicit OperatorLog(std::ostream& output);

    void status(std::string_view message);
    void status(std::string_view context, std::string_view message);
    void warning(std::string_view message);
    void warning(std::string_view context, std::string_view message);
    void error(std::string_view message);
    void error(std::string_view context, std::string_view message);

private:
    void write(std::string_view context, std::string_view severity,
               std::string_view message);

    std::ostream& output_;
    std::mutex mutex_;
};

}  // namespace keysearcher

#endif
