/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Deterministic reconnect-policy tests. Supplying the clock and jitter keeps
 * the full two-minute schedule testable without sleeping.
 */
#include "reconnect_policy.hpp"

#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>

int main()
{
    using namespace std::chrono_literals;
    keysearcher::ReconnectPolicy policy;
    const auto epoch = keysearcher::ReconnectPolicy::Clock::time_point{};
    constexpr std::array expected{1s, 2s, 4s, 8s, 16s, 30s, 60s, 120s, 120s};
    auto now = epoch;
    for (const auto delay : expected) {
        const auto actual = policy.record_failure(now, 0.0);
        if (actual != delay || policy.attempt_permitted(now) ||
            !policy.attempt_permitted(now + delay)) {
            std::cerr << "reconnect schedule or attempt boundary is incorrect\n";
            return EXIT_FAILURE;
        }
        now += delay;
    }
    policy.record_success();
    if (policy.offline() || !policy.attempt_permitted(now) ||
        policy.record_failure(now, -1.0) != 800ms) {
        std::cerr << "reconnect reset or lower jitter bound is incorrect\n";
        return EXIT_FAILURE;
    }
    policy.record_success();
    if (policy.record_failure(now, 1.0) != 1200ms) {
        std::cerr << "upper jitter bound is incorrect\n";
        return EXIT_FAILURE;
    }
    policy.record_success();
    if (policy.record_failure(now, 99.0) != 1200ms) {
        std::cerr << "jitter input was not clamped\n";
        return EXIT_FAILURE;
    }
    auto fake_now = epoch;
    unsigned sleeps = 0;
    const bool elapsed = keysearcher::interruptible_wait_until(
        epoch + 1s, [&] { return fake_now; },
        [&](std::chrono::milliseconds delay) {
            fake_now += delay;
            ++sleeps;
        },
        [&] { return sleeps == 2U; });
    if (elapsed || sleeps != 2U || fake_now > epoch + 400ms) {
        std::cerr << "reconnect wait was not promptly interruptible\n";
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher reconnect-policy tests passed\n";
    return EXIT_SUCCESS;
}
