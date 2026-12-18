/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider registry core. Provider validation and device enumeration happen at
 * registration so malformed optional components cannot leak into executor
 * selection. Backend creation later uses the same owned provider instance.
 */
#include "gpu_provider_registry.hpp"

#include <stdexcept>
#include <string_view>
#include <utility>

namespace keysearcher {
namespace {

bool same_reference(const DiscoveredGpu& discovered,
                    const GpuDeviceReference& reference)
{
    return discovered.reference == reference;
}

}  // namespace

GpuProviderRegistry GpuProviderRegistry::from_builtin(
    std::vector<BuiltinGpuProvider> builtin_providers)
{
    GpuProviderRegistry registry;
    for (BuiltinGpuProvider& builtin : builtin_providers) {
        const std::string description =
            "built-in " + builtin.expected_name + " GPU provider";
        registry.add_provider(std::move(builtin.expected_name),
                              std::move(builtin.provider), description);
    }
    return registry;
}

const std::vector<DiscoveredGpu>& GpuProviderRegistry::devices() const noexcept
{
    return devices_;
}

const std::vector<std::string>& GpuProviderRegistry::warnings() const noexcept
{
    return warnings_;
}

std::unique_ptr<SearchBackend> GpuProviderRegistry::make_backend(
    const GpuDeviceReference& device, unsigned duty_cycle_percent) const
{
    bool was_discovered = false;
    for (const DiscoveredGpu& candidate : devices_) {
        if (same_reference(candidate, device)) {
            was_discovered = true;
            break;
        }
    }
    if (!was_discovered) {
        throw std::invalid_argument(
            "GPU device was not returned by provider discovery: " +
            device.provider_name + ":" +
            std::to_string(device.provider_device_index));
    }
    for (const ProviderRecord& provider : providers_) {
        if (provider.name == device.provider_name) {
            return make_provider_backend(provider.provider,
                                         device.provider_device_index,
                                         duty_cycle_percent);
        }
    }
    throw std::logic_error("discovered GPU refers to an unregistered provider");
}

std::vector<GpuPerformanceVariant> GpuProviderRegistry::performance_variants(
    const GpuDeviceReference& device) const
{
    bool was_discovered = false;
    for (const DiscoveredGpu& candidate : devices_) {
        was_discovered = was_discovered || same_reference(candidate, device);
    }
    if (!was_discovered) {
        throw std::invalid_argument(
            "GPU device was not returned by provider discovery: " +
            device.provider_name + ":" +
            std::to_string(device.provider_device_index));
    }
    for (const ProviderRecord& provider : providers_) {
        if (provider.name != device.provider_name) {
            continue;
        }
        std::vector<GpuPerformanceVariant> variants =
            discover_gpu_performance_variants(
                provider.provider, device.provider_device_index);
        if (variants.empty()) {
            variants.push_back(GpuPerformanceVariant{
                "production", "Production kernel", 0U, true, {}});
        }
        return variants;
    }
    throw std::logic_error("discovered GPU refers to an unregistered provider");
}

std::unique_ptr<GpuPerformanceBackend>
GpuProviderRegistry::make_performance_backend(
    const GpuDeviceReference& device, std::string_view variant_id) const
{
    const std::vector<GpuPerformanceVariant> variants =
        performance_variants(device);
    bool was_enumerated = false;
    for (const GpuPerformanceVariant& variant : variants) {
        was_enumerated = was_enumerated || variant.id == variant_id;
    }
    if (!was_enumerated) {
        throw std::invalid_argument(
            "GPU performance variant was not returned by its provider: " +
            std::string(variant_id));
    }
    for (const ProviderRecord& provider : providers_) {
        if (provider.name != device.provider_name) {
            continue;
        }
        if (!provider.provider.performance) {
            return make_provider_backend(
                provider.provider, device.provider_device_index, 100U);
        }
        return make_provider_performance_backend(
            provider.provider, device.provider_device_index, variant_id);
    }
    throw std::logic_error("discovered GPU refers to an unregistered provider");
}

void GpuProviderRegistry::add_provider(std::string expected_name,
                                       GpuProviderInstance provider,
                                       std::string source_description)
{
    try {
        validate_gpu_provider(provider.table);
        const std::string provider_name(provider.table.provider_name);
        if (provider_name != expected_name) {
            warnings_.push_back(
                source_description + " reported provider name " +
                provider_name + "; expected " + expected_name);
            return;
        }
        bool duplicate_provider = false;
        for (const ProviderRecord& candidate : providers_) {
            if (candidate.name == provider_name) {
                duplicate_provider = true;
                break;
            }
        }
        if (duplicate_provider) {
            warnings_.push_back(source_description +
                                " duplicates registered provider " +
                                provider_name);
            return;
        }

        const ProviderDiscoveryResult discovery =
            discover_provider_devices(provider);
        for (const std::string& warning : discovery.warnings) {
            warnings_.push_back(provider_name + " GPU provider: " + warning);
        }

        providers_.push_back(
            ProviderRecord{provider_name, std::move(provider)});
        for (const ProviderDeviceInfo& device : discovery.devices) {
            const GpuDeviceReference reference{
                provider_name, device.device_index};
            bool duplicate_reference = false;
            bool duplicate_stable_id = false;
            for (const DiscoveredGpu& candidate : devices_) {
                duplicate_reference =
                    duplicate_reference || same_reference(candidate, reference);
                duplicate_stable_id = duplicate_stable_id ||
                                      candidate.stable_id == device.stable_id;
            }
            if (duplicate_reference || duplicate_stable_id) {
                warnings_.push_back(
                    provider_name + " GPU provider returned duplicate device " +
                    device.stable_id);
                continue;
            }
            devices_.push_back(DiscoveredGpu{
                reference, device.stable_id, device.display_name,
                device.compute_major, device.compute_minor});
        }
    } catch (const std::exception& error) {
        warnings_.push_back(source_description + " rejected: " + error.what());
    }
}

}  // namespace keysearcher
