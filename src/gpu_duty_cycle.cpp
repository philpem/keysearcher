/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "gpu_duty_cycle.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace keysearcher {

GpuDutyCycleController::GpuDutyCycleController(
    unsigned duty_cycle_percent, Now now, Wait wait)
    : duty_cycle_percent_(duty_cycle_percent), now_(std::move(now)),
      wait_(std::move(wait))
{
    if (duty_cycle_percent_ == 0U || duty_cycle_percent_ > 100U) {
        throw std::invalid_argument("GPU duty cycle must be between 1 and 100");
    }
    if (!now_ || !wait_) {
        throw std::invalid_argument("GPU duty-cycle clock and wait are required");
    }
    active_started_ = now_();
}

void GpuDutyCycleController::batch_complete()
{
    const Clock::time_point completed = now_();
    const Clock::duration active = completed - active_started_;
    if (duty_cycle_percent_ < 100U && active > Clock::duration::zero()) {
        const Clock::duration period = active * 100 / duty_cycle_percent_;
        const Clock::duration idle = period - active;
        if (idle > Clock::duration::zero()) {
            wait_(idle);
        }
    }
    active_started_ = now_();
}

std::uint64_t GpuDutyCycleController::sustainable_rate(
    std::uint64_t unrestricted_rate, unsigned duty_cycle_percent)
{
    if (duty_cycle_percent == 0U || duty_cycle_percent > 100U) {
        throw std::invalid_argument("GPU duty cycle must be between 1 and 100");
    }
    const std::uint64_t scaled =
        (unrestricted_rate / 100U) * duty_cycle_percent +
        ((unrestricted_rate % 100U) * duty_cycle_percent) / 100U;
    return unrestricted_rate == 0U ? 0U : std::max<std::uint64_t>(scaled, 1U);
}

}  // namespace keysearcher
