/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Device-independent smoke test for the real shared library ABI. A CI host
 * normally has no Intel GPU, so enumeration ending cleanly is expected; if a
 * device is exposed, its stable identity is checked without running work.
 */
#include <keysearcher/gpu_provider.h>
#include <keysearcher/gpu_performance_provider.h>

#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string_view>

using ProviderQuery = keysearcher_gpu_status (*)(
    std::uint32_t, keysearcher_gpu_provider_v2*, std::size_t, char*,
    std::size_t);
using PerformanceProviderQuery = keysearcher_gpu_status (*)(
    std::uint32_t, keysearcher_gpu_performance_provider_v1*, std::size_t,
    char*, std::size_t);

bool has_error(const std::array<char, 512>& error)
{
    return error.front() != '\0' && error.back() == '\0';
}

class SharedLibrary {
public:
    explicit SharedLibrary(const char* path)
        : handle_(dlopen(path, RTLD_NOW | RTLD_LOCAL))
    {
    }

    ~SharedLibrary()
    {
        if (handle_ != nullptr) {
            dlclose(handle_);
        }
    }

    SharedLibrary(const SharedLibrary&) = delete;
    SharedLibrary& operator=(const SharedLibrary&) = delete;

    void* get() const noexcept { return handle_; }

private:
    void* handle_;
};

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "usage: provider_abi_tests PROVIDER-LIBRARY\n";
        return 2;
    }
    SharedLibrary library(argv[1]);
    if (library.get() == nullptr) {
        std::cerr << "cannot load provider: " << dlerror() << '\n';
        return 1;
    }
    void* raw_query = dlsym(library.get(), "keysearcher_gpu_provider_query");
    if (raw_query == nullptr) {
        std::cerr << "provider query symbol is absent: " << dlerror() << '\n';
        return 1;
    }
    ProviderQuery query = nullptr;
    static_assert(sizeof(query) == sizeof(raw_query));
    std::memcpy(&query, &raw_query, sizeof(query));

    void* raw_performance_query = dlsym(
        library.get(), "keysearcher_gpu_performance_provider_query");
    if (raw_performance_query == nullptr) {
        std::cerr << "performance query symbol is absent: " << dlerror()
                  << '\n';
        return 1;
    }
    PerformanceProviderQuery performance_query = nullptr;
    static_assert(sizeof(performance_query) == sizeof(raw_performance_query));
    std::memcpy(&performance_query, &raw_performance_query,
                sizeof(performance_query));

    keysearcher_gpu_provider_v2 provider{};
    std::array<char, 512> error{};
    if (query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2 + 1U, &provider,
            sizeof(provider), error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        !has_error(error)) {
        std::cerr << "ABI query accepted an unsupported version or omitted its diagnostic\n";
        return 1;
    }
    error.fill('\0');
    if (query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2, nullptr, sizeof(provider),
            error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        !has_error(error)) {
        std::cerr << "ABI query accepted a null table or omitted its diagnostic\n";
        return 1;
    }
    error.fill('\0');
    if (query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2, &provider,
            sizeof(provider) - 1U, error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        !has_error(error)) {
        std::cerr << "ABI query accepted a short table or omitted its diagnostic\n";
        return 1;
    }
    char one_byte_error = 'x';
    if (query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2 + 1U, &provider,
            sizeof(provider), &one_byte_error, 1U) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        one_byte_error != '\0') {
        std::cerr << "ABI query did not terminate a one-byte diagnostic buffer\n";
        return 1;
    }
    error.fill('\0');
    if (query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2, &provider, sizeof(provider),
            error.data(), error.size()) != KEYSEARCHER_GPU_STATUS_OK) {
        std::cerr << "ABI query failed: " << error.data() << '\n';
        return 1;
    }
    if (provider.struct_size < sizeof(provider) ||
        provider.abi_version != KEYSEARCHER_GPU_PROVIDER_ABI_V2 ||
        std::string_view(provider.provider_name) != "sycl" ||
        std::string_view(provider.provider_version) != "sycl-bitslice-v1" ||
        provider.enumerate_device == nullptr || provider.create_device == nullptr ||
        provider.destroy_device == nullptr ||
        provider.configuration_fingerprint == nullptr ||
        provider.benchmark == nullptr || provider.search == nullptr ||
        provider.telemetry == nullptr) {
        std::cerr << "SYCL provider returned an incomplete ABI table\n";
        return 1;
    }

    keysearcher_gpu_performance_provider_v1 performance_provider{};
    error.fill('\0');
    if (performance_query(
            KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1,
            &performance_provider, sizeof(performance_provider),
            error.data(), error.size()) != KEYSEARCHER_GPU_STATUS_OK ||
        performance_provider.struct_size < sizeof(performance_provider) ||
        performance_provider.abi_version !=
            KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 ||
        performance_provider.enumerate_variant == nullptr ||
        performance_provider.create_variant_device == nullptr) {
        std::cerr << "SYCL provider returned an incomplete performance ABI table: "
                  << error.data() << '\n';
        return 1;
    }
    error.fill('\0');
    if (performance_query(
            KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 + 1U,
            &performance_provider, sizeof(performance_provider),
            error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        !has_error(error)) {
        std::cerr << "performance ABI accepted an unsupported version"
                  << " or omitted its diagnostic\n";
        return 1;
    }

    error.fill('\0');
    if (provider.enumerate_device(
            0U, nullptr, error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        !has_error(error)) {
        std::cerr << "enumeration accepted a null output or omitted its diagnostic\n";
        return 1;
    }
    error.fill('\0');
    if (provider.create_device(
            0U, nullptr, error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        !has_error(error)) {
        std::cerr << "device creation accepted a null handle output or omitted its diagnostic\n";
        return 1;
    }
    if (provider.configuration_fingerprint(
            nullptr, nullptr, 0U, error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        provider.benchmark(
            nullptr, nullptr, error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT ||
        provider.search(
            nullptr, nullptr, nullptr, nullptr, error.data(), error.size()) !=
            KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT) {
        std::cerr << "provider operation accepted a null device or output\n";
        return 1;
    }
    provider.destroy_device(nullptr);

    keysearcher_gpu_device_info_v1 invalid{};
    invalid.struct_size = sizeof(invalid) - 1U;
    if (provider.enumerate_device(0U, &invalid, error.data(), error.size()) !=
        KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT) {
        std::cerr << "enumeration accepted a short device structure\n";
        return 1;
    }

    keysearcher_gpu_device_info_v1 device{};
    device.struct_size = sizeof(device);
    error.fill('\0');
    const keysearcher_gpu_status status = provider.enumerate_device(
        0U, &device, error.data(), error.size());
    if (status == KEYSEARCHER_GPU_STATUS_END) {
        return 0;
    }
    if (status != KEYSEARCHER_GPU_STATUS_OK) {
        std::cerr << "device enumeration failed: " << error.data() << '\n';
        return 1;
    }
    if (std::string_view(device.stable_id).rfind("sycl-", 0U) != 0U ||
        std::strlen(device.stable_id) != 37U || device.display_name[0] == '\0') {
        std::cerr << "enumerated Intel device has an invalid identity\n";
        return 1;
    }
    return 0;
}
