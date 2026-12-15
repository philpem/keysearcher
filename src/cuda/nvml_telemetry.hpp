/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Optional NVIDIA Management Library (NVML) telemetry. The implementation
 * loads the driver library at runtime so CUDA search remains usable when NVML
 * is absent. Device selection uses the CUDA-reported PCI address because NVML
 * and CUDA device indices are not required to have the same ordering.
 */
#ifndef KEYSEARCHER_CUDA_NVML_TELEMETRY_HPP
#define KEYSEARCHER_CUDA_NVML_TELEMETRY_HPP

#include <keysearcher/search_backend.hpp>

#include "../gpu/linux_hwmon_telemetry.hpp"

#include <memory>
#include <optional>
#include <string>

namespace keysearcher::cuda {

using NvmlDevice = void*;

struct NvmlUtilization {
    unsigned gpu;
    unsigned memory;
};

/* Function table kept public to this internal header so device matching and
 * partial-field behavior can be tested without an NVIDIA driver. */
struct NvmlApi {
    using Initialize = int (*)();
    using Shutdown = int (*)();
    using DeviceByPciBusId = int (*)(const char*, NvmlDevice*);
    using Temperature = int (*)(NvmlDevice, unsigned, unsigned*);
    using PowerUsage = int (*)(NvmlDevice, unsigned*);
    using UtilizationRates = int (*)(NvmlDevice, NvmlUtilization*);

    Initialize initialize = nullptr;
    Shutdown shutdown = nullptr;
    DeviceByPciBusId device_by_pci_bus_id = nullptr;
    Temperature temperature = nullptr;
    PowerUsage power_usage = nullptr;
    UtilizationRates utilization_rates = nullptr;
};

std::string nvml_pci_bus_id(const gpu::PciAddress& address);
NvmlDevice find_nvml_device(
    const NvmlApi& api, const gpu::PciAddress& address);
std::optional<GpuTelemetry> read_nvml_telemetry(
    const NvmlApi& api, NvmlDevice device);

class NvmlTelemetrySource {
public:
    ~NvmlTelemetrySource();
    NvmlTelemetrySource(const NvmlTelemetrySource&) = delete;
    NvmlTelemetrySource& operator=(const NvmlTelemetrySource&) = delete;

    std::optional<GpuTelemetry> read() const;

    class Implementation;
    explicit NvmlTelemetrySource(std::unique_ptr<Implementation> implementation);

private:
    std::unique_ptr<Implementation> implementation_;
};

/* Return no source when the driver library, required entry points,
 * initialization or exact PCI-device lookup is unavailable. */
std::unique_ptr<NvmlTelemetrySource> make_nvml_telemetry_source(
    const gpu::PciAddress& address);

}  // namespace keysearcher::cuda

#endif
