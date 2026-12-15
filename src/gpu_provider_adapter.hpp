/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side adapter from the versioned C GPU-provider ABI to the worker's C++
 * SearchBackend contract. It validates provider evidence, owns opaque handles
 * and prevents exceptions from crossing callback boundaries.
 */
#ifndef KEYSEARCHER_GPU_PROVIDER_ADAPTER_HPP
#define KEYSEARCHER_GPU_PROVIDER_ADAPTER_HPP

#include <keysearcher/gpu_provider.h>
#include <keysearcher/search_backend.hpp>

#include <memory>
#include <string>
#include <vector>

namespace keysearcher {

struct ProviderDeviceInfo {
    unsigned device_index;
    std::string stable_id;
    std::string display_name;
    unsigned compute_major;
    unsigned compute_minor;
};

struct ProviderDiscoveryResult {
    std::vector<ProviderDeviceInfo> devices;
    std::vector<std::string> warnings;
};

/* A provider table does not own the code containing its function pointers.
 * Dynamic providers attach their shared-library lifetime here so backends may
 * safely outlive discovery and registry objects. Built-in providers leave the
 * lifetime empty. */
struct GpuProviderInstance {
    keysearcher_gpu_provider_v2 table;
    std::shared_ptr<void> library_lifetime;
};

void validate_gpu_provider(const keysearcher_gpu_provider_v2& provider);

ProviderDiscoveryResult discover_provider_devices(
    const keysearcher_gpu_provider_v2& provider);
ProviderDiscoveryResult discover_provider_devices(
    const GpuProviderInstance& provider);

std::unique_ptr<SearchBackend> make_provider_backend(
    const keysearcher_gpu_provider_v2& provider, unsigned device_index,
    unsigned duty_cycle_percent = 100U);
std::unique_ptr<SearchBackend> make_provider_backend(
    const GpuProviderInstance& provider, unsigned device_index,
    unsigned duty_cycle_percent = 100U);

}  // namespace keysearcher

#endif
