/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Device-independent tests for NVML PCI matching and partial telemetry. The
 * function table avoids loading or requiring an NVIDIA driver in CI.
 */
#include "cuda/nvml_telemetry.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>

namespace {

int device_token = 0;
const keysearcher::cuda::NvmlDevice kDevice = &device_token;

int temperature(keysearcher::cuda::NvmlDevice device, unsigned sensor,
                unsigned* value)
{
    if (device != kDevice || sensor != 0U || value == nullptr) {
        return 1;
    }
    *value = 69U;
    return 0;
}

int unsupported_power(keysearcher::cuda::NvmlDevice, unsigned*)
{
    return 3;
}

int utilization(keysearcher::cuda::NvmlDevice device,
                keysearcher::cuda::NvmlUtilization* value)
{
    if (device != kDevice || value == nullptr) {
        return 1;
    }
    value->gpu = 85U;
    value->memory = 12U;
    return 0;
}

int unavailable_temperature(
    keysearcher::cuda::NvmlDevice, unsigned, unsigned*)
{
    return 3;
}

int device_by_pci_bus_id(
    const char* bus_id, keysearcher::cuda::NvmlDevice* device)
{
    if (bus_id == nullptr || device == nullptr ||
        std::strcmp(bus_id, "00000000:0a:00.0") != 0) {
        return 1;
    }
    *device = kDevice;
    return 0;
}

}  // namespace

int main()
{
    const keysearcher::gpu::PciAddress address{0U, 0x0aU, 0U, 0U};
    if (keysearcher::cuda::nvml_pci_bus_id(address) != "00000000:0a:00.0") {
        std::cerr << "NVML PCI bus ID does not match the CUDA device address\n";
        return EXIT_FAILURE;
    }

    const keysearcher::cuda::NvmlApi matching_api{
        nullptr, nullptr, device_by_pci_bus_id, nullptr, nullptr, nullptr};
    if (keysearcher::cuda::find_nvml_device(matching_api, address) != kDevice) {
        std::cerr << "NVML did not select the CUDA device by exact PCI bus ID\n";
        return EXIT_FAILURE;
    }

    const keysearcher::cuda::NvmlApi partial_api{
        nullptr, nullptr, nullptr, temperature, unsupported_power, utilization};
    const std::optional<keysearcher::GpuTelemetry> sample =
        keysearcher::cuda::read_nvml_telemetry(partial_api, kDevice);
    if (!sample || sample->temperature_celsius != 69.0 ||
        sample->power_watts || sample->utilization_percent != 85.0) {
        std::cerr << "NVML partial telemetry was not converted correctly\n";
        return EXIT_FAILURE;
    }

    const keysearcher::cuda::NvmlApi unavailable_api{
        nullptr, nullptr, nullptr, unavailable_temperature,
        unsupported_power, nullptr};
    if (keysearcher::cuda::read_nvml_telemetry(unavailable_api, kDevice)) {
        std::cerr << "unsupported NVML fields did not remain absent\n";
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher NVML telemetry tests passed\n";
    return EXIT_SUCCESS;
}
