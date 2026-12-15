/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Runtime NVML loading and read-only telemetry queries. Required lifecycle and
 * PCI lookup symbols establish one exact device; each measurement symbol is
 * optional so older or capability-limited drivers can return partial data.
 */
#include "nvml_telemetry.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <utility>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace keysearcher::cuda {
namespace {

constexpr int kNvmlSuccess = 0;
constexpr unsigned kNvmlTemperatureGpu = 0U;

class DynamicLibrary {
public:
    DynamicLibrary()
    {
#if defined(_WIN32)
        handle_ = LoadLibraryExW(
            L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (handle_ == nullptr) {
            handle_ = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
        }
#endif
    }

    ~DynamicLibrary()
    {
#if defined(_WIN32)
        if (handle_ != nullptr) {
            FreeLibrary(handle_);
        }
#else
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
#endif
    }

    DynamicLibrary(const DynamicLibrary&) = delete;
    DynamicLibrary& operator=(const DynamicLibrary&) = delete;

    bool loaded() const noexcept { return handle_ != nullptr; }

    template <typename Function>
    Function symbol(const char* name) const noexcept
    {
#if defined(_WIN32)
        const FARPROC raw_symbol = GetProcAddress(handle_, name);
#else
        void* const raw_symbol = dlsym(handle_, name);
#endif
        static_assert(sizeof(Function) == sizeof(raw_symbol));
        /* POSIX does not define a direct data-pointer to function-pointer
         * conversion. Copy the representation, as the provider loader does,
         * while retaining the compile-time size check. */
        Function function = nullptr;
        std::memcpy(&function, &raw_symbol, sizeof(function));
        return function;
    }

private:
#if defined(_WIN32)
    HMODULE handle_ = nullptr;
#else
    void* handle_ = nullptr;
#endif
};

}  // namespace

class NvmlTelemetrySource::Implementation {
public:
    Implementation(std::unique_ptr<DynamicLibrary> library, NvmlApi api,
                   NvmlDevice device)
        : library_(std::move(library)), api_(api), device_(device)
    {
    }

    ~Implementation()
    {
        if (api_.shutdown != nullptr) {
            static_cast<void>(api_.shutdown());
        }
    }

    std::optional<GpuTelemetry> read() const
    {
        return read_nvml_telemetry(api_, device_);
    }

private:
    /* Keep the library loaded until after the last function call. */
    std::unique_ptr<DynamicLibrary> library_;
    NvmlApi api_;
    NvmlDevice device_;
};

std::string nvml_pci_bus_id(const gpu::PciAddress& address)
{
    std::array<char, 32U> bus_id{};
    const int length = std::snprintf(
        bus_id.data(), bus_id.size(), "%08x:%02x:%02x.%x", address.domain,
        address.bus, address.device, address.function);
    if (length < 0 || static_cast<std::size_t>(length) >= bus_id.size()) {
        return {};
    }
    return bus_id.data();
}

std::optional<GpuTelemetry> read_nvml_telemetry(
    const NvmlApi& api, NvmlDevice device)
{
    GpuTelemetry telemetry;
    unsigned value = 0U;
    if (api.temperature != nullptr &&
        api.temperature(device, kNvmlTemperatureGpu, &value) == kNvmlSuccess &&
        value <= 250U) {
        telemetry.temperature_celsius = static_cast<double>(value);
    }
    value = 0U;
    if (api.power_usage != nullptr &&
        api.power_usage(device, &value) == kNvmlSuccess) {
        telemetry.power_watts = static_cast<double>(value) / 1000.0;
    }
    NvmlUtilization utilization{};
    if (api.utilization_rates != nullptr &&
        api.utilization_rates(device, &utilization) == kNvmlSuccess &&
        utilization.gpu <= 100U) {
        telemetry.utilization_percent = static_cast<double>(utilization.gpu);
    }
    if (!telemetry.temperature_celsius && !telemetry.power_watts &&
        !telemetry.utilization_percent) {
        return std::nullopt;
    }
    return telemetry;
}

NvmlDevice find_nvml_device(
    const NvmlApi& api, const gpu::PciAddress& address)
{
    if (api.device_by_pci_bus_id == nullptr) {
        return nullptr;
    }
    const std::string bus_id = nvml_pci_bus_id(address);
    NvmlDevice device = nullptr;
    if (bus_id.empty() ||
        api.device_by_pci_bus_id(bus_id.c_str(), &device) != kNvmlSuccess) {
        return nullptr;
    }
    return device;
}

NvmlTelemetrySource::NvmlTelemetrySource(
    std::unique_ptr<Implementation> implementation)
    : implementation_(std::move(implementation))
{
}

NvmlTelemetrySource::~NvmlTelemetrySource() = default;

std::optional<GpuTelemetry> NvmlTelemetrySource::read() const
{
    return implementation_->read();
}

std::unique_ptr<NvmlTelemetrySource> make_nvml_telemetry_source(
    const gpu::PciAddress& address)
{
    auto library = std::make_unique<DynamicLibrary>();
    if (!library->loaded()) {
        return {};
    }
    NvmlApi api{
        library->symbol<NvmlApi::Initialize>("nvmlInit_v2"),
        library->symbol<NvmlApi::Shutdown>("nvmlShutdown"),
        library->symbol<NvmlApi::DeviceByPciBusId>(
            "nvmlDeviceGetHandleByPciBusId_v2"),
        library->symbol<NvmlApi::Temperature>("nvmlDeviceGetTemperature"),
        library->symbol<NvmlApi::PowerUsage>("nvmlDeviceGetPowerUsage"),
        library->symbol<NvmlApi::UtilizationRates>(
            "nvmlDeviceGetUtilizationRates"),
    };
    if (api.initialize == nullptr || api.shutdown == nullptr ||
        api.device_by_pci_bus_id == nullptr ||
        api.initialize() != kNvmlSuccess) {
        return {};
    }
    NvmlDevice device = find_nvml_device(api, address);
    if (device == nullptr) {
        static_cast<void>(api.shutdown());
        return {};
    }
    auto implementation = std::make_unique<NvmlTelemetrySource::Implementation>(
        std::move(library), api, device);
    return std::unique_ptr<NvmlTelemetrySource>(
        new NvmlTelemetrySource(std::move(implementation)));
}

}  // namespace keysearcher::cuda
