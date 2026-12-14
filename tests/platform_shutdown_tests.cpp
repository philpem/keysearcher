/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Verifies the two-stage POSIX shutdown state independently of worker and
 * network timing. Each process installs the production handlers exactly once.
 */
#include "platform.hpp"

#include <csignal>
#include <iostream>

int main()
{
    keysearcher::platform::install_shutdown_handlers();
    if (keysearcher::platform::shutdown_request() !=
        keysearcher::platform::ShutdownRequest::none) {
        std::cerr << "shutdown state was not initially clear\n";
        return 1;
    }

    std::raise(SIGINT);
    if (keysearcher::platform::shutdown_request() !=
        keysearcher::platform::ShutdownRequest::drain) {
        std::cerr << "first signal did not request a draining shutdown\n";
        return 1;
    }

    std::raise(SIGTERM);
    if (keysearcher::platform::shutdown_request() !=
        keysearcher::platform::ShutdownRequest::abandon) {
        std::cerr << "second signal did not request assignment abandonment\n";
        return 1;
    }
    return 0;
}
