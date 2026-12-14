/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Verify that the separately compiled provider identity retains the exact
 * revision supplied by the packaging build.
 */
#include "build_identity.hpp"

#include <iostream>
#include <string_view>

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "usage: build_identity_tests EXPECTED_BUILD_ID\n";
        return 1;
    }
    const std::string_view expected = argv[1];
    const std::string_view actual =
        keysearcher::hip_provider::provider_build_id();
    if (actual != expected) {
        std::cerr << "HIP provider build identity mismatch: expected "
                  << expected << ", actual " << actual << '\n';
        return 1;
    }
    return 0;
}
