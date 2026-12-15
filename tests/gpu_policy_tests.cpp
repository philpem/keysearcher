/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Unit tests for provider-neutral GPU pacing and Linux telemetry conversion.
 */
#include "gpu/linux_hwmon_telemetry.hpp"
#include "gpu_duty_cycle.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using Clock = keysearcher::GpuDutyCycleController::Clock;

Clock::time_point fake_time{};
Clock::duration waited{};

Clock::time_point fake_now()
{
    return fake_time;
}

void fake_wait(Clock::duration duration)
{
    waited += duration;
    fake_time += duration;
}

bool check_duty_cycle(unsigned percent, std::chrono::milliseconds active,
                      std::chrono::milliseconds expected_wait)
{
    fake_time = Clock::time_point{};
    waited = Clock::duration::zero();
    keysearcher::GpuDutyCycleController controller(
        percent, fake_now, fake_wait);
    fake_time += active;
    controller.batch_complete();
    return std::chrono::duration_cast<std::chrono::milliseconds>(waited) ==
           expected_wait;
}

bool check_hwmon()
{
#if defined(_WIN32)
    /* Windows cannot represent the colon-bearing PCI sysfs directory used by
     * this Linux-only telemetry source. Pacing remains covered on Windows. */
    return true;
#else
    const auto suffix = Clock::now().time_since_epoch().count();
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() /
        ("keysearcher-hwmon-" + std::to_string(suffix));
    const std::filesystem::path directory =
        root / "0000:03:00.0" / "hwmon" / "hwmon7";
    std::filesystem::create_directories(directory);
    {
        std::ofstream(directory / "temp1_input") << "70125\n";
        std::ofstream(directory / "power1_average") << "245500000\n";
        std::ofstream(root / "0000:03:00.0" / "gpu_busy_percent") << "98\n";
    }
    const auto sample = keysearcher::gpu::read_linux_hwmon_telemetry(
        keysearcher::gpu::PciAddress{0U, 3U, 0U, 0U}, root);
    std::filesystem::remove_all(root);
    return sample && sample->temperature_millidegrees_celsius == 70125 &&
           sample->power_milliwatts == 245500U &&
           sample->utilization_permille == 980U;
#endif
}

}  // namespace

int main()
{
    if (!check_duty_cycle(100U, std::chrono::milliseconds(100),
                          std::chrono::milliseconds(0)) ||
        !check_duty_cycle(50U, std::chrono::milliseconds(100),
                          std::chrono::milliseconds(100)) ||
        !check_duty_cycle(25U, std::chrono::milliseconds(100),
                          std::chrono::milliseconds(300))) {
        std::cerr << "GPU duty-cycle controller calculated the wrong idle time\n";
        return EXIT_FAILURE;
    }
    if (keysearcher::GpuDutyCycleController::sustainable_rate(1234567U, 25U) !=
            308641U ||
        keysearcher::GpuDutyCycleController::sustainable_rate(7U, 5U) != 1U) {
        std::cerr << "GPU sustainable benchmark rate was scaled incorrectly\n";
        return EXIT_FAILURE;
    }
    bool rejected_invalid_duty_cycle = false;
    try {
        keysearcher::GpuDutyCycleController invalid(0U, fake_now, fake_wait);
    } catch (const std::invalid_argument&) {
        rejected_invalid_duty_cycle = true;
    }
    if (!rejected_invalid_duty_cycle || !check_hwmon()) {
        std::cerr << "GPU policy validation or hwmon telemetry failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher GPU policy tests passed\n";
    return EXIT_SUCCESS;
}
