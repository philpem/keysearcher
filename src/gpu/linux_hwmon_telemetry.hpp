/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Read Linux DRM hwmon measurements for one PCI function. Vendor providers
 * supply the PCI address they already obtained from their compute runtime;
 * this module owns sysfs paths, units and validation.
 */
#ifndef KEYSEARCHER_LINUX_HWMON_TELEMETRY_HPP
#define KEYSEARCHER_LINUX_HWMON_TELEMETRY_HPP

#include <cstdint>
#include <filesystem>
#include <optional>

namespace keysearcher::gpu {

struct PciAddress {
    std::uint32_t domain;
    std::uint32_t bus;
    std::uint32_t device;
    std::uint32_t function;
};

struct LinuxHwmonTelemetry {
    std::optional<std::int32_t> temperature_millidegrees_celsius;
    std::optional<std::uint64_t> power_milliwatts;
    std::optional<std::uint32_t> utilization_permille;
};

std::optional<LinuxHwmonTelemetry> read_linux_hwmon_telemetry(
    const PciAddress& address,
    const std::filesystem::path& pci_devices_root =
        "/sys/bus/pci/devices");

}  // namespace keysearcher::gpu

#endif
