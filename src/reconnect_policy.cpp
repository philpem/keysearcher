/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Bounded exponential reconnect schedule with fleet-spreading jitter. The
 * first eight failures advance through 1--120 seconds; later failures remain
 * capped. Successful exchanges reset the schedule completely.
 */
#include "reconnect_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace keysearcher {
namespace {

constexpr std::array<long, 8> kScheduleSeconds{
    1L, 2L, 4L, 8L, 16L, 30L, 60L, 120L};
constexpr double kJitterRatio = 0.20;

}  // namespace

bool ReconnectPolicy::offline() const noexcept
{
    return offline_;
}

bool ReconnectPolicy::attempt_permitted(Clock::time_point now) const noexcept
{
    return !offline_ || now >= next_attempt_;
}

std::chrono::milliseconds ReconnectPolicy::record_failure(
    Clock::time_point now, double jitter_fraction) noexcept
{
    offline_ = true;
    const std::size_t index = std::min(failure_count_, kScheduleSeconds.size() - 1U);
    ++failure_count_;
    const double bounded_jitter = std::clamp(jitter_fraction, -1.0, 1.0);
    const double multiplier = 1.0 + bounded_jitter * kJitterRatio;
    const auto delay = std::chrono::milliseconds(static_cast<long long>(
        std::llround(static_cast<double>(kScheduleSeconds[index]) * 1000.0 *
                     multiplier)));
    next_attempt_ = now + delay;
    return delay;
}

void ReconnectPolicy::record_success() noexcept
{
    offline_ = false;
    failure_count_ = 0;
    next_attempt_ = Clock::time_point{};
}

ReconnectPolicy::Clock::time_point ReconnectPolicy::next_attempt() const noexcept
{
    return next_attempt_;
}

}  // namespace keysearcher
