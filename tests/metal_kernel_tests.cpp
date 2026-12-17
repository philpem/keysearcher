/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Physical Apple GPU smoke test for the production Metal engine. Group zero
 * contains only the all-zero key, giving a bounded end-to-end differential
 * check against the portable CMD05 reference without benchmark-scale work.
 */
#include "metal/engine.hpp"

#include <keysearcher/cmd05.hpp>

#include <cstdlib>
#include <iostream>

namespace {

[[noreturn]] void fail(const char* message)
{
    std::cerr << "metal kernel test failed: " << message << '\n';
    std::exit(1);
}

}  // namespace

int main()
{
    const keysearcher::metal_backend::DiscoveryResult discovery =
        keysearcher::metal_backend::discover_devices();
    if (discovery.devices.empty()) {
        std::cout << "Metal device unavailable; physical kernel test skipped\n";
        return 77;
    }

    const keysearcher::cmd05::Key expected_key{};
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(expected_key);
    bool candidate_seen = false;
    std::uint64_t progress = 0U;
    unsigned batches = 0U;

    keysearcher::metal_backend::MetalEngine engine(
        discovery.devices.front().provider_index);
    const keysearcher::metal_backend::SearchResult result = engine.search(
        0U, 1U, target,
        [&](const keysearcher::cmd05::Key& candidate) {
            candidate_seen = candidate == expected_key;
            return candidate_seen;
        },
        [&](std::uint64_t groups) {
            progress = groups;
            return true;
        },
        [&]() {
            ++batches;
            return true;
        });

    if (!candidate_seen || result.candidates_tested != 1U ||
        result.candidates_found != 1U || progress != 1U || batches != 1U) {
        fail("single-candidate search result or callbacks disagree");
    }
    std::cout << "Metal Apple" << discovery.devices.front().apple_family
              << " kernel smoke passed on "
              << discovery.devices.front().display_name << '\n';
    return 0;
}
