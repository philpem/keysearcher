/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-neutral GPU launch pacing. A provider reports only synchronized
 * batch boundaries; this controller converts measured active time into an
 * idle interval without placing timing policy in CUDA, HIP or SYCL code.
 */
#ifndef KEYSEARCHER_GPU_DUTY_CYCLE_HPP
#define KEYSEARCHER_GPU_DUTY_CYCLE_HPP

#include <chrono>
#include <cstdint>
#include <functional>

namespace keysearcher {

class GpuDutyCycleController {
public:
    using Clock = std::chrono::steady_clock;
    using Now = std::function<Clock::time_point()>;
    using Wait = std::function<void(Clock::duration)>;

    GpuDutyCycleController(unsigned duty_cycle_percent, Now now, Wait wait);

    /* Called after the provider has synchronized one launch and delivered its
     * validated candidate/progress callbacks. */
    void batch_complete();

    static std::uint64_t sustainable_rate(std::uint64_t unrestricted_rate,
                                          unsigned duty_cycle_percent);

private:
    unsigned duty_cycle_percent_;
    Now now_;
    Wait wait_;
    Clock::time_point active_started_;
};

}  // namespace keysearcher

#endif
