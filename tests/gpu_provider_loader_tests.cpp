/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Dynamic GPU-provider loader tests. They exercise trusted path derivation,
 * normal absence, rejection of links and writable files, private $ORIGIN
 * dependency loading, ABI symbol validation, process-lifetime pinning, and the
 * crucial guarantee that an adapted backend retains the provider library after
 * discovery is destroyed.
 */
#include "gpu_provider_loader.hpp"

#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {

bool is_nonzero_byte(std::uint8_t byte)
{
    return byte != 0U;
}

struct CandidateEvidence {
    unsigned count = 0U;

    void operator()(const keysearcher::cmd05::Key& candidate)
    {
        if (std::any_of(candidate.begin(), candidate.end(), is_nonzero_byte)) {
            throw std::runtime_error("dynamic provider changed candidate bytes");
        }
        ++count;
    }
};

struct ProgressEvidence {
    std::uint64_t groups = 0U;

    void operator()(std::uint64_t completed)
    {
        groups = completed;
    }
};

class TemporaryDirectory {
public:
    TemporaryDirectory()
    {
        std::string pattern =
            (std::filesystem::temp_directory_path() /
             "keysearcher-provider-loader-XXXXXX")
                .string();
        pattern.push_back('\0');
        char* created = mkdtemp(pattern.data());
        if (created == nullptr) {
            throw std::runtime_error("cannot create provider-loader test directory");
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

bool contains(std::string_view value, std::string_view expected)
{
    return value.find(expected) != std::string_view::npos;
}

std::filesystem::path stage_provider(
    const std::filesystem::path& source,
    const std::filesystem::path& destination_directory)
{
    const std::filesystem::path destination =
        destination_directory / source.filename();
    std::filesystem::copy_file(source, destination);
    if (chmod(destination.c_str(), 0644) != 0) {
        throw std::runtime_error("cannot secure staged provider permissions");
    }
    return destination;
}

void stage_private_runtime(const std::filesystem::path& source,
                           const std::filesystem::path& provider_directory)
{
    const std::filesystem::path runtime_directory =
        provider_directory / "mock-runtime";
    std::filesystem::create_directory(runtime_directory);
    const std::filesystem::path destination =
        runtime_directory / source.filename();
    std::filesystem::copy_file(source, destination);
    if (chmod(destination.c_str(), 0644) != 0) {
        throw std::runtime_error("cannot secure staged runtime permissions");
    }
}

bool test_path_policy(const std::filesystem::path& mock_provider)
{
    if (keysearcher::gpu_provider_directory_for_executable(
            "/opt/keysearcher/bin/keysearcher") !=
            "/opt/keysearcher/bin/keysearcher-providers" ||
        !keysearcher::installed_gpu_provider_directory().is_absolute()) {
        std::cerr << "provider directory is not derived from the executable\n";
        return false;
    }
    bool rejected_relative = false;
    try {
        (void)keysearcher::gpu_provider_directory_for_executable("keysearcher");
    } catch (const std::invalid_argument&) {
        rejected_relative = true;
    }
    const keysearcher::ProviderLibraryLoadResult relative =
        keysearcher::load_gpu_provider_library(mock_provider.filename());
    if (!rejected_relative ||
        relative.status != keysearcher::ProviderLibraryStatus::rejected ||
        !contains(relative.diagnostic, "must be absolute")) {
        std::cerr << "provider loader accepted a relative search path\n";
        return false;
    }

    const keysearcher::ProviderLibraryLoadResult absent =
        keysearcher::load_gpu_provider_library(
            mock_provider.parent_path() / "missing-provider.so");
    if (absent.status != keysearcher::ProviderLibraryStatus::absent ||
        absent.provider || !absent.diagnostic.empty()) {
        std::cerr << "missing provider was not treated as normal absence\n";
        return false;
    }
    return true;
}

bool test_file_policy(const std::filesystem::path& mock_provider)
{
    TemporaryDirectory temporary;
    const std::filesystem::path link = temporary.path() / "provider-link.so";
    std::filesystem::create_symlink(mock_provider, link);
    const keysearcher::ProviderLibraryLoadResult linked =
        keysearcher::load_gpu_provider_library(link);
    if (linked.status != keysearcher::ProviderLibraryStatus::rejected ||
        !contains(linked.diagnostic, "cannot open")) {
        std::cerr << "provider loader accepted a symbolic link\n";
        return false;
    }

    const std::filesystem::path physical_directory =
        temporary.path() / "physical";
    std::filesystem::create_directory(physical_directory);
    const std::filesystem::path physical_provider =
        stage_provider(mock_provider, physical_directory);
    const std::filesystem::path directory_link =
        temporary.path() / "linked-directory";
    std::filesystem::create_directory_symlink(physical_directory, directory_link);
    const keysearcher::ProviderLibraryLoadResult linked_parent =
        keysearcher::load_gpu_provider_library(
            directory_link / physical_provider.filename());
    if (linked_parent.status != keysearcher::ProviderLibraryStatus::rejected ||
        !contains(linked_parent.diagnostic, "not a physical directory")) {
        std::cerr << "provider loader accepted a symbolic-link directory\n";
        return false;
    }

    const std::filesystem::path writable =
        temporary.path() / "writable-provider.so";
    std::filesystem::copy_file(mock_provider, writable);
    if (chmod(writable.c_str(), 0664) != 0) {
        throw std::runtime_error("cannot set provider test permissions");
    }
    const keysearcher::ProviderLibraryLoadResult insecure =
        keysearcher::load_gpu_provider_library(writable);
    if (insecure.status != keysearcher::ProviderLibraryStatus::rejected ||
        !contains(insecure.diagnostic, "writable by group")) {
        std::cerr << "provider loader accepted a group-writable library\n";
        return false;
    }

    const std::filesystem::path writable_directory =
        temporary.path() / "writable-directory";
    std::filesystem::create_directory(writable_directory);
    const std::filesystem::path provider_in_writable_directory =
        stage_provider(mock_provider, writable_directory);
    if (chmod(writable_directory.c_str(), 0770) != 0) {
        throw std::runtime_error("cannot set provider directory permissions");
    }
    const keysearcher::ProviderLibraryLoadResult insecure_directory =
        keysearcher::load_gpu_provider_library(provider_in_writable_directory);
    if (insecure_directory.status !=
            keysearcher::ProviderLibraryStatus::rejected ||
        !contains(insecure_directory.diagnostic,
                  "parent directory is writable by group")) {
        std::cerr << "provider loader accepted a group-writable directory\n";
        return false;
    }
    return true;
}

bool test_missing_symbol(const std::filesystem::path& not_provider)
{
    const keysearcher::ProviderLibraryLoadResult result =
        keysearcher::load_gpu_provider_library(not_provider);
    if (result.status != keysearcher::ProviderLibraryStatus::rejected ||
        result.provider ||
        !contains(result.diagnostic, "keysearcher_gpu_provider_query")) {
        std::cerr << "library without provider symbol was not rejected: "
                  << result.diagnostic << '\n';
        return false;
    }
    return true;
}

bool test_provider_remains_resident(const std::filesystem::path& mock_provider)
{
    {
        keysearcher::ProviderLibraryLoadResult loaded =
            keysearcher::load_gpu_provider_library(mock_provider);
        if (loaded.status != keysearcher::ProviderLibraryStatus::loaded ||
            !loaded.provider) {
            std::cerr << "valid dynamic provider did not load for pinning test: "
                      << loaded.diagnostic << '\n';
            return false;
        }
    }

    /* RTLD_NOLOAD observes the loader state without loading an absent object.
     * Provider mappings must remain present after the final C++ owner is gone
     * so vendor shutdown code cannot delay process termination. */
    void* resident = dlopen(mock_provider.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (resident == nullptr) {
        std::cerr << "dynamic provider was unloaded before process exit\n";
        return false;
    }
    if (dlclose(resident) != 0) {
        std::cerr << "cannot release provider pinning test reference\n";
        return false;
    }
    return true;
}

bool test_provider_lifetime(const std::filesystem::path& mock_provider)
{
    keysearcher::ProviderLibraryLoadResult loaded =
        keysearcher::load_gpu_provider_library(mock_provider);
    if (loaded.status != keysearcher::ProviderLibraryStatus::loaded ||
        !loaded.provider || !loaded.diagnostic.empty()) {
        std::cerr << "valid dynamic provider did not load: "
                  << loaded.diagnostic << '\n';
        return false;
    }
    const keysearcher::ProviderDiscoveryResult discovery =
        keysearcher::discover_provider_devices(*loaded.provider);
    if (discovery.devices.size() != 1U ||
        discovery.devices.front().stable_id != "dynamic-mock-9") {
        std::cerr << "dynamic provider discovery evidence changed\n";
        return false;
    }
    const std::vector<keysearcher::GpuPerformanceVariant> variants =
        keysearcher::discover_gpu_performance_variants(
            *loaded.provider, discovery.devices.front().device_index);
    if (variants.size() != 2U || !variants.front().production ||
        variants.front().id != "production" ||
        variants.front().resources.architecture != "mock-architecture" ||
        variants.front().resources.registers_per_work_item != 32U ||
        variants.front().resources.benchmark_candidates != 1234567U ||
        variants.back().production ||
        variants.back().id != "experimental" ||
        variants.back().resources.registers_per_work_item != 48U) {
        std::cerr << "dynamic performance variants changed\n";
        return false;
    }
    std::unique_ptr<keysearcher::GpuPerformanceBackend> experimental =
        keysearcher::make_provider_performance_backend(
            *loaded.provider, discovery.devices.front().device_index,
            "experimental");
    const keysearcher::GpuPerformanceSample sample =
        experimental->capture_performance_sample();
    if (experimental->configuration_fingerprint() !=
            "dynamic-mock-v1-experimental" ||
        experimental->benchmark() != 1234567U ||
        sample.candidates_per_second != 1234567U ||
        sample.candidates_tested != 1234567U ||
        sample.wall_time_nanoseconds != UINT64_C(1000000000) ||
        sample.device_time_nanoseconds != UINT64_C(750000000) ||
        sample.launch_count != 4U) {
        std::cerr << "dynamic performance variant selected wrong backend\n";
        return false;
    }
    std::unique_ptr<keysearcher::SearchBackend> backend =
        keysearcher::make_provider_backend(
            *loaded.provider, discovery.devices.front().device_index);
    loaded.provider.reset();

    CandidateEvidence candidate_evidence;
    ProgressEvidence progress_evidence;
    keysearcher::cmd05::Key expected_key{};
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(expected_key);
    const keysearcher::SearchResult search = backend->search(
        0U, 2U, target, std::ref(candidate_evidence),
        std::ref(progress_evidence));
    if (backend->kind() != "dynamic-mock" ||
        backend->backend_version() != "dynamic-mock-v1" ||
        backend->configuration_fingerprint() != "dynamic-mock-v1" ||
        backend->benchmark() != 987654U || search.candidates_tested != 2U ||
        search.candidates_found != 1U || candidate_evidence.count != 1U ||
        progress_evidence.groups != 2U) {
        std::cerr << "backend did not retain dynamic provider behavior\n";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 4) {
        std::cerr <<
            "usage: gpu_provider_loader_tests PROVIDER NOT_PROVIDER RUNTIME\n";
        return EXIT_FAILURE;
    }
    /* Build directories commonly inherit a cooperative group-writable umask,
     * which the production loader intentionally rejects. Stage package-like
     * read-only copies in a private directory for the positive loader tests. */
    TemporaryDirectory staged;
    const std::filesystem::path mock_provider = stage_provider(
        std::filesystem::absolute(argv[1]), staged.path());
    stage_private_runtime(std::filesystem::absolute(argv[3]), staged.path());
    const std::filesystem::path not_provider = stage_provider(
        std::filesystem::absolute(argv[2]), staged.path());
    if (!test_path_policy(mock_provider) || !test_file_policy(mock_provider) ||
        !test_missing_symbol(not_provider) ||
        !test_provider_remains_resident(mock_provider) ||
        !test_provider_lifetime(mock_provider)) {
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher dynamic GPU-provider loader tests passed\n";
    return EXIT_SUCCESS;
}
