/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Control-plane reconnect scheduling. This component owns only the long-lived
 * outage state; the HTTP layer retains its short retry policy and transport
 * classification. Callers supply time and jitter so tests need no real waits.
 */
#ifndef KEYSEARCHER_RECONNECT_POLICY_HPP
#define KEYSEARCHER_RECONNECT_POLICY_HPP

#include <algorithm>
#include <chrono>
#include <cstddef>

namespace keysearcher {

class ReconnectPolicy {
public:
    using Clock = std::chrono::steady_clock;

    bool offline() const noexcept;
    bool attempt_permitted(Clock::time_point now) const noexcept;

    // jitter_fraction is clamped to [-1, 1]. The resulting variation is at
    // most 20 percent of the schedule entry.
    std::chrono::milliseconds record_failure(Clock::time_point now,
                                             double jitter_fraction) noexcept;
    void record_success() noexcept;
    Clock::time_point next_attempt() const noexcept;

private:
    bool offline_ = false;
    std::size_t failure_count_ = 0;
    Clock::time_point next_attempt_{};
};

// Sleep in short slices so a second shutdown request can interrupt even the
// capped two-minute reconnect delay. Injected time and sleep functions make
// this behaviour deterministic in unit tests.
template <typename Now, typename Sleep, typename Interrupted>
bool interruptible_wait_until(ReconnectPolicy::Clock::time_point deadline,
                              Now&& now, Sleep&& sleep,
                              Interrupted&& interrupted)
{
    using namespace std::chrono_literals;
    for (;;) {
        if (interrupted()) {
            return false;
        }
        const auto current = now();
        if (current >= deadline) {
            return true;
        }
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - current);
        sleep(std::min(remaining + 1ms, 200ms));
    }
}

}  // namespace keysearcher

#endif
