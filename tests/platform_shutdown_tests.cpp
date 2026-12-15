/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Verifies the two-stage POSIX shutdown state independently of worker and
 * network timing. Each process installs the production handlers exactly once.
 */
#include "platform.hpp"

#include <csignal>
#include <iostream>
#include <string_view>

int main(int argc, char** argv)
{
    if (argc == 2 && std::string_view(argv[1]) == "--internal") {
        keysearcher::platform::request_shutdown(
            keysearcher::platform::ShutdownRequest::drain);
        if (keysearcher::platform::shutdown_request() !=
            keysearcher::platform::ShutdownRequest::drain) {
            std::cerr << "internal drain request was not observable\n";
            return 1;
        }
        keysearcher::platform::request_shutdown(
            keysearcher::platform::ShutdownRequest::abandon);
        keysearcher::platform::request_shutdown(
            keysearcher::platform::ShutdownRequest::drain);
        if (keysearcher::platform::shutdown_request() !=
            keysearcher::platform::ShutdownRequest::abandon) {
            std::cerr << "internal shutdown request did not retain escalation\n";
            return 1;
        }
        return 0;
    }
    if (argc != 1) {
        std::cerr << "usage: platform_shutdown_tests [--internal]\n";
        return 1;
    }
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
