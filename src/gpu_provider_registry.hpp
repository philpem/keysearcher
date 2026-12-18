/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Authoritative registry for built-in and optional GPU providers. It owns
 * provider code lifetimes, aggregates isolated discovery diagnostics and maps
 * structural provider/device references to SearchBackend instances.
 */
#ifndef KEYSEARCHER_GPU_PROVIDER_REGISTRY_HPP
#define KEYSEARCHER_GPU_PROVIDER_REGISTRY_HPP

#include "gpu_device.hpp"
#include "gpu_provider_adapter.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher {

struct BuiltinGpuProvider {
    std::string expected_name;
    GpuProviderInstance provider;
};

class GpuProviderRegistry {
public:
    /* Register built-in providers without consulting the filesystem. Invalid
     * providers are isolated as warnings, matching optional provider policy. */
    static GpuProviderRegistry from_builtin(
        std::vector<BuiltinGpuProvider> builtin_providers);

    /* Linux package discovery. Only the registry's fixed adjacent-library
     * allowlist is tried; absence is silent and every other load failure is
     * retained in warnings(). */
    static GpuProviderRegistry discover_allowlisted(
        const std::filesystem::path& provider_directory,
        std::vector<BuiltinGpuProvider> builtin_providers);
    static GpuProviderRegistry discover_installed_allowlisted(
        std::vector<BuiltinGpuProvider> builtin_providers);

    GpuProviderRegistry(GpuProviderRegistry&&) noexcept = default;
    GpuProviderRegistry& operator=(GpuProviderRegistry&&) noexcept = default;
    GpuProviderRegistry(const GpuProviderRegistry&) = delete;
    GpuProviderRegistry& operator=(const GpuProviderRegistry&) = delete;

    const std::vector<DiscoveredGpu>& devices() const noexcept;
    const std::vector<std::string>& warnings() const noexcept;

    /* Construct only a device returned by devices(). The backend retains any
     * dynamic library independently and may outlive this registry. */
    std::unique_ptr<SearchBackend> make_backend(
        const GpuDeviceReference& device,
        unsigned duty_cycle_percent = 100U) const;

    /* Performance capture uses provider-declared variants. Providers without
     * the optional experiment ABI expose one synthetic production entry. */
    std::vector<GpuPerformanceVariant> performance_variants(
        const GpuDeviceReference& device) const;
    std::unique_ptr<GpuPerformanceBackend> make_performance_backend(
        const GpuDeviceReference& device,
        std::string_view variant_id) const;

private:
    struct ProviderRecord {
        std::string name;
        GpuProviderInstance provider;
    };

    GpuProviderRegistry() = default;

    void add_provider(std::string expected_name,
                      GpuProviderInstance provider,
                      std::string source_description);

    std::vector<ProviderRecord> providers_;
    std::vector<DiscoveredGpu> devices_;
    std::vector<std::string> warnings_;
};

}  // namespace keysearcher

#endif
