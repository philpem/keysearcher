/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef KEYSEARCHER_DIAGNOSTIC_SYSTEM_INFORMATION_HPP
#define KEYSEARCHER_DIAGNOSTIC_SYSTEM_INFORMATION_HPP

#include <string>

namespace keysearcher {

struct DiagnosticSystemInformation {
    std::string operating_system;
    std::string kernel_version;
    std::string process_architecture;
    std::string loader_runtime;
};

}  // namespace keysearcher

#endif
