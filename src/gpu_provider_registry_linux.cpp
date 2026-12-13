/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Linux package discovery for the GPU provider registry. Filenames are a fixed
 * source allowlist rather than directory contents or environment-controlled
 * paths, keeping optional vendor code an explicit packaging decision.
 */
#include "gpu_provider_registry.hpp"

#include "gpu_provider_loader.hpp"

#include <array>
#include <string_view>
#include <utility>

namespace keysearcher {
namespace {

struct AllowlistedProvider {
    std::string_view provider_name;
    std::string_view filename;
};

constexpr std::array<AllowlistedProvider, 2> kOptionalProviders = {{
    {"hip", "libkeysearcher_gpu_hip.so"},
    {"sycl", "libkeysearcher_gpu_sycl.so"},
}};

}  // namespace

GpuProviderRegistry GpuProviderRegistry::discover_allowlisted(
    const std::filesystem::path& provider_directory,
    std::vector<BuiltinGpuProvider> builtin_providers)
{
    GpuProviderRegistry registry =
        GpuProviderRegistry::from_builtin(std::move(builtin_providers));
    for (const AllowlistedProvider& allowlisted : kOptionalProviders) {
        const std::filesystem::path path =
            provider_directory / allowlisted.filename;
        ProviderLibraryLoadResult loaded = load_gpu_provider_library(path);
        if (loaded.status == ProviderLibraryStatus::absent) {
            continue;
        }
        if (loaded.status == ProviderLibraryStatus::rejected) {
            registry.warnings_.push_back(std::move(loaded.diagnostic));
            continue;
        }
        if (!loaded.provider) {
            registry.warnings_.push_back(
                "GPU provider " + path.string() +
                " loader returned no provider after a successful load");
            continue;
        }
        registry.add_provider(
            std::string(allowlisted.provider_name),
            std::move(*loaded.provider), "GPU provider " + path.string());
    }
    return registry;
}

GpuProviderRegistry GpuProviderRegistry::discover_installed_allowlisted(
    std::vector<BuiltinGpuProvider> builtin_providers)
{
    return discover_allowlisted(installed_gpu_provider_directory(),
                                std::move(builtin_providers));
}

}  // namespace keysearcher
