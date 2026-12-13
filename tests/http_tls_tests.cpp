/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "http_tls.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>

int main()
{
    try {
        keysearcher::http_tls::validate_backend();
        std::cout << "libcurl TLS backend: "
                  << keysearcher::http_tls::backend_name() << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "TLS backend policy failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
