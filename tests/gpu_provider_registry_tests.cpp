/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Registry policy tests using complete shared-library providers. They verify
 * silent absence, per-provider failure isolation, structural multi-provider
 * selection, backend/library lifetime and unchanged CUDA stable identity.
 */
#include <keysearcher/backend_self_test.hpp>

#include "gpu_provider_loader.hpp"
#include "gpu_provider_registry.hpp"

#include <sys/stat.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

class TemporaryDirectory {
public:
    TemporaryDirectory()
    {
        std::string pattern =
            (std::filesystem::temp_directory_path() /
             "keysearcher-provider-registry-XXXXXX")
                .string();
        pattern.push_back('\0');
        char* created = mkdtemp(pattern.data());
        if (created == nullptr) {
            throw std::runtime_error("cannot create provider registry test directory");
        }
        path_ = created;
    }

    ~TemporaryDirectory()
    {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path& path() const noexcept
    {
        return path_;
    }

private:
    std::filesystem::path path_;
};

bool contains(std::string_view text, std::string_view expected)
{
    return text.find(expected) != std::string_view::npos;
}

std::filesystem::path stage_file(const std::filesystem::path& source,
                                 const std::filesystem::path& directory,
                                 std::string_view filename)
{
    const std::filesystem::path destination = directory / filename;
    std::filesystem::copy_file(source, destination);
    if (chmod(destination.c_str(), 0644) != 0) {
        throw std::runtime_error("cannot secure staged registry test file");
    }
    return destination;
}

keysearcher::BuiltinGpuProvider load_builtin(
    std::string expected_name, const std::filesystem::path& source)
{
    TemporaryDirectory staged;
    const std::filesystem::path provider =
        stage_file(source, staged.path(), "builtin-provider.so");
    keysearcher::ProviderLibraryLoadResult loaded =
        keysearcher::load_gpu_provider_library(provider);
    if (loaded.status != keysearcher::ProviderLibraryStatus::loaded ||
        !loaded.provider) {
        throw std::runtime_error("cannot load built-in registry test provider: " +
                                 loaded.diagnostic);
    }
    return keysearcher::BuiltinGpuProvider{
        std::move(expected_name), std::move(*loaded.provider)};
}

const keysearcher::DiscoveredGpu* find_device(
    const keysearcher::GpuProviderRegistry& registry,
    std::string_view provider_name)
{
    for (const keysearcher::DiscoveredGpu& device : registry.devices()) {
        if (device.reference.provider_name == provider_name) {
            return &device;
        }
    }
    return nullptr;
}

bool test_absent_optional_providers()
{
    TemporaryDirectory empty;
    keysearcher::GpuProviderRegistry registry =
        keysearcher::GpuProviderRegistry::discover_allowlisted(empty.path(), {});
    if (!registry.devices().empty() || !registry.warnings().empty()) {
        std::cerr << "absent optional providers produced devices or warnings\n";
        return false;
    }
    return true;
}

bool test_malformed_provider_isolation(
    const std::filesystem::path& sycl_provider,
    const std::filesystem::path& not_provider)
{
    TemporaryDirectory staged;
    stage_file(not_provider, staged.path(), "libkeysearcher_gpu_hip.so");
    stage_file(sycl_provider, staged.path(), "libkeysearcher_gpu_sycl.so");
    keysearcher::GpuProviderRegistry registry =
        keysearcher::GpuProviderRegistry::discover_allowlisted(staged.path(), {});
    if (find_device(registry, "hip") != nullptr ||
        find_device(registry, "sycl") == nullptr ||
        registry.warnings().size() != 1U ||
        !contains(registry.warnings().front(),
                  "keysearcher_gpu_provider_query")) {
        std::cerr << "malformed provider was not isolated from valid provider\n";
        return false;
    }
    return true;
}

bool test_allowlist_name_compatibility(
    const std::filesystem::path& sycl_provider)
{
    TemporaryDirectory staged;
    stage_file(sycl_provider, staged.path(), "libkeysearcher_gpu_hip.so");
    keysearcher::GpuProviderRegistry registry =
        keysearcher::GpuProviderRegistry::discover_allowlisted(staged.path(), {});
    if (!registry.devices().empty() || registry.warnings().size() != 1U ||
        !contains(registry.warnings().front(),
                  "reported provider name sycl; expected hip")) {
        std::cerr << "allowlisted filename accepted the wrong provider kind\n";
        return false;
    }
    return true;
}

bool test_multi_provider_selection(
    const std::filesystem::path& cuda_provider,
    const std::filesystem::path& hip_provider,
    const std::filesystem::path& sycl_provider)
{
    TemporaryDirectory staged;
    stage_file(hip_provider, staged.path(), "libkeysearcher_gpu_hip.so");
    stage_file(sycl_provider, staged.path(), "libkeysearcher_gpu_sycl.so");
    std::vector<keysearcher::BuiltinGpuProvider> builtin;
    builtin.push_back(load_builtin("cuda", cuda_provider));
    keysearcher::GpuProviderRegistry registry =
        keysearcher::GpuProviderRegistry::discover_allowlisted(
            staged.path(), std::move(builtin));
    if (!registry.warnings().empty() || registry.devices().size() != 3U) {
        std::cerr << "multi-provider discovery returned "
                  << registry.devices().size() << " devices and "
                  << registry.warnings().size() << " warning(s)\n";
        for (const std::string& warning : registry.warnings()) {
            std::cerr << warning << '\n';
        }
        return false;
    }
    const keysearcher::DiscoveredGpu* cuda = find_device(registry, "cuda");
    const keysearcher::DiscoveredGpu* hip = find_device(registry, "hip");
    const keysearcher::DiscoveredGpu* sycl = find_device(registry, "sycl");
    if (cuda == nullptr || hip == nullptr || sycl == nullptr ||
        cuda->stable_id != "cuda-aaaa" || hip->stable_id != "hip-bbbb" ||
        sycl->stable_id != "sycl-cccc") {
        std::cerr << "provider/device identities changed during discovery\n";
        return false;
    }
    for (const keysearcher::DiscoveredGpu& device : registry.devices()) {
        const std::unique_ptr<keysearcher::SearchBackend> backend =
            registry.make_backend(device.reference);
        if (backend->kind() != device.reference.provider_name ||
            backend->benchmark() != 1000000U) {
            std::cerr << "structural device selection chose the wrong provider\n";
            return false;
        }
        static_cast<void>(keysearcher::run_backend_self_test(*backend));
    }
    bool rejected_unknown_device = false;
    try {
        static_cast<void>(registry.make_backend(
            keysearcher::GpuDeviceReference{"hip", 99U}));
    } catch (const std::invalid_argument&) {
        rejected_unknown_device = true;
    }
    if (!rejected_unknown_device) {
        std::cerr << "registry constructed an undiscovered provider device\n";
        return false;
    }
    return true;
}

bool test_backend_outlives_registry(const std::filesystem::path& hip_provider)
{
    std::unique_ptr<keysearcher::SearchBackend> backend;
    {
        TemporaryDirectory staged;
        stage_file(hip_provider, staged.path(), "libkeysearcher_gpu_hip.so");
        keysearcher::GpuProviderRegistry registry =
            keysearcher::GpuProviderRegistry::discover_allowlisted(
                staged.path(), {});
        const keysearcher::DiscoveredGpu* hip = find_device(registry, "hip");
        if (hip == nullptr) {
            std::cerr << "lifetime test did not discover HIP provider\n";
            return false;
        }
        backend = registry.make_backend(hip->reference);
    }
    if (backend->kind() != "hip" || backend->benchmark() != 1000000U) {
        std::cerr << "backend lost provider after registry destruction\n";
        return false;
    }
    static_cast<void>(keysearcher::run_backend_self_test(*backend));
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 5) {
        std::cerr << "usage: gpu_provider_registry_tests "
                     "CUDA_PROVIDER HIP_PROVIDER SYCL_PROVIDER NOT_PROVIDER\n";
        return EXIT_FAILURE;
    }
    if (!test_absent_optional_providers() ||
        !test_malformed_provider_isolation(argv[3], argv[4]) ||
        !test_allowlist_name_compatibility(argv[3]) ||
        !test_multi_provider_selection(argv[1], argv[2], argv[3]) ||
        !test_backend_outlives_registry(argv[2])) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
