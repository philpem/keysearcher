/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA backend ownership and device discovery. Backend construction configures
 * the selected device to block its host thread while synchronizing and warms
 * the primary context. Every public operation then selects its device before
 * touching CUDA state and delegates canonical fibre work to fibre_core.cu.
 */
#include "internal.hpp"
#include "native_backend.hpp"
#include "nvml_telemetry.hpp"
#if defined(__linux__)
#include "../gpu/linux_hwmon_telemetry.hpp"
#endif

#include <cuda_runtime.h>

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>

namespace keysearcher::cuda {
namespace {

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " (cuda_status=" +
                                 std::to_string(static_cast<int>(status)) +
                                 "): " +
                                 cudaGetErrorString(status));
    }
}

}  // namespace

void select_device(unsigned device_index)
{
    check_cuda(cudaSetDevice(static_cast<int>(device_index)),
               "select CUDA device");
}

void initialize_cuda_context(unsigned device_index)
{
    select_device(device_index);
    unsigned flags = 0U;
    check_cuda(cudaGetDeviceFlags(&flags), "inspect CUDA device flags");
    if ((flags & cudaDeviceScheduleMask) != cudaDeviceScheduleBlockingSync) {
        check_cuda(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync),
                   "configure blocking CUDA synchronization");
    }
    check_cuda(cudaFree(nullptr), "initialize CUDA context");
}

}  // namespace keysearcher::cuda

namespace keysearcher {
namespace {

class CudaBackend final : public SearchBackend {
public:
    explicit CudaBackend(unsigned device_index)
        : device_index_(device_index),
          domain_(cuda::build_fibre_domain(cuda::full_byte_positions()))
    {
        cuda::initialize_cuda_context(device_index_);
        cudaDeviceProp properties{};
        const cudaError_t status = cudaGetDeviceProperties(
            &properties, static_cast<int>(device_index_));
        if (status != cudaSuccess) {
            throw std::runtime_error(
                std::string("inspect selected CUDA device: ") +
                cudaGetErrorString(status));
        }
        configuration_fingerprint_ = "cuda-word-bitsliced-v1." +
            std::to_string(properties.major) + "." +
            std::to_string(properties.minor);
        pci_address_ = gpu::PciAddress{
            static_cast<std::uint32_t>(properties.pciDomainID),
            static_cast<std::uint32_t>(properties.pciBusID),
            static_cast<std::uint32_t>(properties.pciDeviceID), 0U};
        nvml_telemetry_ = cuda::make_nvml_telemetry_source(pci_address_);
    }

    std::string_view kind() const noexcept override { return "cuda"; }
    std::string_view backend_version() const noexcept override
    {
        return "cuda-word-bitsliced-v1";
    }
    std::string_view configuration_fingerprint() const noexcept override
    {
        return configuration_fingerprint_;
    }

    std::uint64_t benchmark() const override
    {
        constexpr std::uint64_t kCandidateCount = UINT64_C(100000000);
        const cuda::Target target = {
            0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
        };
        const std::uint64_t first_group =
            cuda::canonical_group_number(255, 255, 255, 0);

        cuda::select_device(device_index_);
        const auto start = std::chrono::steady_clock::now();
        const SearchResult result = cuda::search_fibres(
            domain_, first_group, domain_.group_count - first_group,
            kCandidateCount, target, "cuda-benchmark",
            cuda::FibreKernel::word_bitsliced, cuda::SearchOutput::quiet);
        const auto nanoseconds = std::chrono::duration_cast<
            std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
                                     .count();
        if (nanoseconds <= 0) {
            throw std::runtime_error("CUDA benchmark clock did not advance");
        }
        const std::uint64_t rate = result.candidates_tested *
            UINT64_C(1000000000) / static_cast<std::uint64_t>(nanoseconds);
        return rate == 0 ? 1 : rate;
    }

    std::optional<GpuTelemetry> gpu_telemetry() const override
    {
        GpuTelemetry result;
        if (nvml_telemetry_) {
            if (const std::optional<GpuTelemetry> nvml =
                    nvml_telemetry_->read()) {
                result = *nvml;
            }
        }
#if defined(__linux__)
        const std::optional<gpu::LinuxHwmonTelemetry> sample =
            gpu::read_linux_hwmon_telemetry(pci_address_);
        if (sample && !result.temperature_celsius &&
            sample->temperature_millidegrees_celsius) {
            result.temperature_celsius =
                static_cast<double>(*sample->temperature_millidegrees_celsius) /
                1000.0;
        }
        if (sample && !result.power_watts && sample->power_milliwatts) {
            result.power_watts =
                static_cast<double>(*sample->power_milliwatts) / 1000.0;
        }
        if (sample && !result.utilization_percent &&
            sample->utilization_permille) {
            result.utilization_percent =
                static_cast<double>(*sample->utilization_permille) / 10.0;
        }
#endif
        if (!result.temperature_celsius && !result.power_watts &&
            !result.utilization_percent) {
            return std::nullopt;
        }
        return result;
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback& batch_callback) const override
    {
        if (end_group < first_group || end_group > domain_.group_count) {
            throw std::out_of_range("CUDA search fibre interval is invalid");
        }
        cuda::select_device(device_index_);
        return cuda::search_fibres(
            domain_, first_group, end_group - first_group, 0, target,
            "cuda-search", cuda::FibreKernel::word_bitsliced,
            cuda::SearchOutput::quiet,
            &candidate_callback, &progress_callback, &batch_callback);
    }

private:
    unsigned device_index_;
    gpu::PciAddress pci_address_{};
    std::unique_ptr<cuda::NvmlTelemetrySource> nvml_telemetry_;
    cuda::FibreDomain domain_;
    std::string configuration_fingerprint_;
};

std::string cuda_uuid(const cudaUUID_t& uuid)
{
    static constexpr char kHex[] = "0123456789abcdef";
    std::string text;
    text.reserve(32U);
    for (const char byte : uuid.bytes) {
        const unsigned value = static_cast<unsigned>(
            static_cast<unsigned char>(byte));
        text.push_back(kHex[value >> 4U]);
        text.push_back(kHex[value & 0x0FU]);
    }
    return text;
}

}  // namespace

CudaDiscoveryResult discover_cuda_devices_native()
{
    CudaDiscoveryResult result;
    int count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&count);
    if (count_status == cudaErrorNoDevice) {
        return result;
    }
    if (count_status != cudaSuccess) {
        result.warnings.push_back(
            std::string("CUDA discovery unavailable: ") +
            cudaGetErrorString(count_status));
        (void)cudaGetLastError();
        return result;
    }
    for (int index = 0; index < count; ++index) {
        cudaDeviceProp properties{};
        const cudaError_t status = cudaGetDeviceProperties(&properties, index);
        if (status != cudaSuccess) {
            result.warnings.push_back(
                "CUDA device " + std::to_string(index) +
                " could not be inspected: " + cudaGetErrorString(status));
            (void)cudaGetLastError();
            continue;
        }
        result.devices.push_back(CudaDeviceInfo{
            static_cast<unsigned>(index),
            "cuda-" + cuda_uuid(properties.uuid), properties.name,
            properties.major, properties.minor,
        });
    }
    return result;
}

std::unique_ptr<SearchBackend> make_cuda_backend_native(unsigned device_index)
{
    return std::make_unique<CudaBackend>(device_index);
}

}  // namespace keysearcher
