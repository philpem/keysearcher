/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Linux dynamic-library loader for optional GPU providers. Provider paths are
 * absolute and derived from the installed worker executable; neither the
 * current directory nor environment variables participate in discovery.
 * Loaded provider instances retain their library for the full lifetime of any
 * backend created from their ABI table.
 */
#ifndef KEYSEARCHER_GPU_PROVIDER_LOADER_HPP
#define KEYSEARCHER_GPU_PROVIDER_LOADER_HPP

#include "gpu_provider_adapter.hpp"

#include <filesystem>
#include <optional>
#include <string>

namespace keysearcher {

enum class ProviderLibraryStatus {
    absent,
    loaded,
    rejected,
};

struct ProviderLibraryLoadResult {
    ProviderLibraryStatus status;
    std::optional<GpuProviderInstance> provider;
    std::string diagnostic;
};

/* Return the fixed provider directory adjacent to an installed executable.
 * The input must already be an absolute executable path. */
std::filesystem::path gpu_provider_directory_for_executable(
    const std::filesystem::path& executable);

/* Resolve /proc/self/exe and return its provider directory. */
std::filesystem::path installed_gpu_provider_directory();

/* Load one explicitly named absolute provider path. ENOENT is normal absence;
 * malformed, insecure or incompatible files are rejected with context. */
ProviderLibraryLoadResult load_gpu_provider_library(
    const std::filesystem::path& path);

}  // namespace keysearcher

#endif
