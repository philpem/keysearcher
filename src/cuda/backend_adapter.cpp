/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Statically linked CUDA-provider entry point. This uses the same ABI query and
 * host adapter as a future dynamically loaded provider, so changing packaging
 * does not change discovery, executor identity or search behaviour.
 */
#include <keysearcher/cuda_backend.hpp>
#include <keysearcher/gpu_provider.h>

#include "../gpu_provider_adapter.hpp"

#include <array>
#include <stdexcept>

namespace keysearcher {
namespace {

keysearcher_gpu_provider_v1 cuda_provider()
{
    keysearcher_gpu_provider_v1 provider{};
    std::array<char, 512U> error{};
    const keysearcher_gpu_status status = keysearcher_gpu_provider_query(
        KEYSEARCHER_GPU_PROVIDER_ABI_V1, &provider, sizeof(provider),
        error.data(), error.size());
    if (status != KEYSEARCHER_GPU_STATUS_OK) {
        throw std::runtime_error(
            std::string("query CUDA provider failed: ") + error.data());
    }
    return provider;
}

}  // namespace

CudaDiscoveryResult discover_cuda_devices()
{
    CudaDiscoveryResult result;
    try {
        const ProviderDiscoveryResult provider_result =
            discover_provider_devices(cuda_provider());
        result.warnings = provider_result.warnings;
        result.devices.reserve(provider_result.devices.size());
        for (const ProviderDeviceInfo& device : provider_result.devices) {
            result.devices.push_back(CudaDeviceInfo{
                device.device_index,
                device.stable_id,
                device.display_name,
                static_cast<int>(device.compute_major),
                static_cast<int>(device.compute_minor),
            });
        }
    } catch (const std::exception& cause) {
        result.warnings.push_back(cause.what());
    }
    return result;
}

std::unique_ptr<SearchBackend> make_cuda_backend(unsigned device_index)
{
    return make_provider_backend(cuda_provider(), device_index);
}

}  // namespace keysearcher
