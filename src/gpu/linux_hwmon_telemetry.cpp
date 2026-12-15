/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "linux_hwmon_telemetry.hpp"

#include <array>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>

namespace keysearcher::gpu {
namespace {

std::string pci_name(const PciAddress& address)
{
    std::array<char, 32U> name{};
    const int length = std::snprintf(
        name.data(), name.size(), "%04x:%02x:%02x.%x", address.domain,
        address.bus, address.device, address.function);
    if (length < 0 || static_cast<std::size_t>(length) >= name.size()) {
        return {};
    }
    return name.data();
}

std::optional<std::int64_t> read_integer(const std::filesystem::path& path)
{
    std::ifstream input(path);
    std::int64_t value = 0;
    if (!(input >> value)) {
        return std::nullopt;
    }
    input >> std::ws;
    if (!input.eof()) {
        return std::nullopt;
    }
    return value;
}

}  // namespace

std::optional<LinuxHwmonTelemetry> read_linux_hwmon_telemetry(
    const PciAddress& address, const std::filesystem::path& pci_devices_root)
{
    const std::string name = pci_name(address);
    if (name.empty()) {
        return std::nullopt;
    }
    const std::filesystem::path device_root = pci_devices_root / name;
    const std::filesystem::path hwmon_root = device_root / "hwmon";
    std::error_code error;
    std::filesystem::directory_iterator entries(hwmon_root, error);

    LinuxHwmonTelemetry result;
    if (!error) {
        for (const std::filesystem::directory_entry& entry : entries) {
            if (!entry.is_directory(error) || error) {
                error.clear();
                continue;
            }
            const std::filesystem::path directory = entry.path();
            if (const auto temperature = read_integer(directory / "temp1_input")) {
                if (*temperature >= -100000 && *temperature <= 250000) {
                    result.temperature_millidegrees_celsius =
                        static_cast<std::int32_t>(*temperature);
                }
            }
            std::optional<std::int64_t> power =
                read_integer(directory / "power1_average");
            if (!power) {
                power = read_integer(directory / "power1_input");
            }
            if (power && *power >= 0 &&
                static_cast<std::uint64_t>(*power) <=
                    std::numeric_limits<std::uint64_t>::max() / 1000U) {
                /* Linux hwmon power attributes are microwatts. */
                result.power_milliwatts =
                    static_cast<std::uint64_t>(*power) / 1000U;
            }
            if (result.temperature_millidegrees_celsius ||
                result.power_milliwatts) {
                break;
            }
        }
    }
    /* AMDGPU exposes aggregate engine activity beside the PCI device rather
     * than inside the standard hwmon sensor directory. Other drivers may omit
     * the field while still supplying temperature or power. */
    if (const auto utilization = read_integer(device_root / "gpu_busy_percent")) {
        if (*utilization >= 0 && *utilization <= 100) {
            result.utilization_permille =
                static_cast<std::uint32_t>(*utilization) * 10U;
        }
    }
    if (!result.temperature_millidegrees_celsius && !result.power_milliwatts &&
        !result.utilization_permille) {
        return std::nullopt;
    }
    return result;
}

}  // namespace keysearcher::gpu
