/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Load optional Linux GPU providers from a trusted installation directory.
 * The loader validates path and file permissions before dlopen(), negotiates
 * the versioned C ABI immediately, and confirms that the pathname still names
 * the inspected file after dlopen(). Loading by the installed pathname is
 * required so ELF $ORIGIN can resolve package-owned runtime libraries. Loaded
 * providers remain resident until process exit because vendor runtimes may own
 * process-global threads and state which cannot be torn down safely. A missing
 * provider is expected; every other failure remains operator-visible.
 */
#include "gpu_provider_loader.hpp"

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace keysearcher {
namespace {

constexpr std::size_t kProviderErrorCapacity = 512U;
constexpr std::size_t kInitialExecutablePathCapacity = 256U;
constexpr std::size_t kMaximumExecutablePathCapacity = 64U * 1024U;

using ProviderQuery = keysearcher_gpu_status (*)(
    uint32_t, keysearcher_gpu_provider_v2*, size_t, char*, size_t);
using PerformanceProviderQuery = keysearcher_gpu_status (*)(
    uint32_t, void*, size_t, char*, size_t);

class FileDescriptor {
public:
    explicit FileDescriptor(int descriptor) : descriptor_(descriptor) {}
    ~FileDescriptor()
    {
        if (descriptor_ >= 0) {
            (void)close(descriptor_);
        }
    }
    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;
    FileDescriptor(FileDescriptor&& other) noexcept
        : descriptor_(std::exchange(other.descriptor_, -1))
    {
    }

    int get() const noexcept
    {
        return descriptor_;
    }

private:
    int descriptor_;
};

class LoadedLibrary {
public:
    LoadedLibrary(void* handle, FileDescriptor file)
        : handle_(handle), file_(std::move(file))
    {
    }

    ~LoadedLibrary()
    {
        if (handle_ != nullptr) {
            (void)dlclose(handle_);
        }
    }

    LoadedLibrary(const LoadedLibrary&) = delete;
    LoadedLibrary& operator=(const LoadedLibrary&) = delete;

private:
    void* handle_;
    /* Retain the descriptor whose device/inode identity was checked against
     * the loaded pathname. This also keeps that exact package file available
     * for the complete provider lifetime if its installation is replaced. */
    FileDescriptor file_;
};

struct ClosePendingLibrary {
    void operator()(void* handle) const noexcept
    {
        if (handle != nullptr) {
            (void)dlclose(handle);
        }
    }
};

std::string dynamic_loader_error(std::string_view operation)
{
    const char* detail = dlerror();
    return std::string(operation) +
           (detail == nullptr ? " failed without a diagnostic" :
                                ": " + std::string(detail));
}

ProviderLibraryLoadResult rejected(const std::filesystem::path& path,
                                   std::string detail)
{
    return ProviderLibraryLoadResult{
        ProviderLibraryStatus::rejected,
        std::nullopt,
        "GPU provider " + path.string() + " rejected: " + std::move(detail),
    };
}

std::filesystem::path running_executable()
{
    std::vector<char> buffer(kInitialExecutablePathCapacity);
    while (buffer.size() <= kMaximumExecutablePathCapacity) {
        const ssize_t count =
            readlink("/proc/self/exe", buffer.data(), buffer.size());
        if (count < 0) {
            throw std::system_error(
                errno, std::generic_category(), "cannot resolve /proc/self/exe");
        }
        const std::size_t length = static_cast<std::size_t>(count);
        if (length < buffer.size()) {
            return std::filesystem::path(std::string(buffer.data(), length));
        }
        buffer.resize(buffer.size() * 2U);
    }
    throw std::runtime_error("installed executable path exceeds 64 KiB");
}

FileDescriptor open_verified_library_file(const std::filesystem::path& path)
{
    FileDescriptor file(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (file.get() < 0) {
        throw std::system_error(errno, std::generic_category(), "cannot open");
    }
    struct stat metadata {};
    if (fstat(file.get(), &metadata) != 0) {
        throw std::system_error(errno, std::generic_category(), "cannot inspect");
    }
    if (!S_ISREG(metadata.st_mode)) {
        throw std::runtime_error("path is not a regular file");
    }
    if ((metadata.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        throw std::runtime_error("file is writable by group or other users");
    }

    const std::filesystem::path directory = path.parent_path();
    struct stat directory_metadata {};
    if (lstat(directory.c_str(), &directory_metadata) != 0) {
        throw std::system_error(
            errno, std::generic_category(), "cannot inspect parent directory");
    }
    if (!S_ISDIR(directory_metadata.st_mode)) {
        throw std::runtime_error("parent path is not a physical directory");
    }
    if ((directory_metadata.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        throw std::runtime_error(
            "parent directory is writable by group or other users");
    }
    return file;
}

void verify_path_still_names_file(const FileDescriptor& inspected_file,
                                  const std::filesystem::path& path)
{
    struct stat inspected_metadata {};
    if (fstat(inspected_file.get(), &inspected_metadata) != 0) {
        throw std::system_error(
            errno, std::generic_category(), "cannot re-inspect open file");
    }
    struct stat current_metadata {};
    if (lstat(path.c_str(), &current_metadata) != 0) {
        throw std::system_error(
            errno, std::generic_category(), "cannot re-inspect loaded path");
    }
    if (!S_ISREG(current_metadata.st_mode) ||
        current_metadata.st_dev != inspected_metadata.st_dev ||
        current_metadata.st_ino != inspected_metadata.st_ino) {
        throw std::runtime_error("provider path changed while loading");
    }
}

ProviderQuery provider_query_symbol(void* library)
{
    dlerror();
    void* symbol = dlsym(library, "keysearcher_gpu_provider_query");
    if (symbol == nullptr) {
        throw std::runtime_error(dynamic_loader_error(
            "find keysearcher_gpu_provider_query symbol"));
    }
    static_assert(sizeof(ProviderQuery) == sizeof(symbol));
    ProviderQuery query = nullptr;
    std::memcpy(&query, &symbol, sizeof(query));
    return query;
}

std::optional<PerformanceProviderQuery> performance_query_symbol(void* library)
{
    dlerror();
    void* symbol = dlsym(
        library, "keysearcher_gpu_performance_provider_query");
    if (symbol == nullptr) {
        (void)dlerror();
        return std::nullopt;
    }
    static_assert(sizeof(PerformanceProviderQuery) == sizeof(symbol));
    PerformanceProviderQuery query = nullptr;
    std::memcpy(&query, &symbol, sizeof(query));
    return query;
}

std::string query_error_detail(
    const std::array<char, kProviderErrorCapacity>& error,
    std::string_view interface_name)
{
    const std::size_t length = strnlen(error.data(), error.size());
    if (length == 0U) {
        return std::string(interface_name) +
               " query failed without a diagnostic";
    }
    if (length == error.size()) {
        return std::string(interface_name) +
               " query returned an unterminated diagnostic";
    }
    return std::string(interface_name) + " query failed: " +
           std::string(error.data(), length);
}

}  // namespace

std::filesystem::path gpu_provider_directory_for_executable(
    const std::filesystem::path& executable)
{
    if (!executable.is_absolute() || executable.filename().empty()) {
        throw std::invalid_argument("worker executable path must be absolute");
    }
    return executable.parent_path() / "keysearcher-providers";
}

std::filesystem::path installed_gpu_provider_directory()
{
    return gpu_provider_directory_for_executable(running_executable());
}

ProviderLibraryLoadResult load_gpu_provider_library(
    const std::filesystem::path& path)
{
    if (!path.is_absolute() || path.filename().empty()) {
        return rejected(path, "provider path must be absolute");
    }
    try {
        FileDescriptor file = open_verified_library_file(path);

        /* dlopen must receive the installed pathname: a descriptor pathname
         * would change ELF $ORIGIN to /proc/self/fd and make adjacent private
         * runtimes impossible to resolve. The directory and file permission
         * checks exclude replacement by other users. Rechecking device/inode
         * identity catches installation races before the ABI is trusted. */
        dlerror();
        /* Device enumeration can create vendor-owned threads and driver state
         * even when it ultimately reports no usable device. Unloading that
         * process-global runtime can block after the worker has otherwise shut
         * down. The operating system reclaims it at process exit; NODELETE
         * preserves that boundary while normal shared ownership still guards
         * every use of provider function pointers. */
        void* raw_library =
            dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
        if (raw_library == nullptr) {
            return rejected(path, dynamic_loader_error("load shared library"));
        }
        std::unique_ptr<void, ClosePendingLibrary> pending_library(raw_library);
        verify_path_still_names_file(file, path);
        const std::shared_ptr<LoadedLibrary> owner =
            std::make_shared<LoadedLibrary>(raw_library, std::move(file));
        static_cast<void>(pending_library.release());
        std::shared_ptr<void> library(owner, raw_library);

        const ProviderQuery query = provider_query_symbol(library.get());
        keysearcher_gpu_provider_v2 table{};
        std::array<char, kProviderErrorCapacity> error{};
        const keysearcher_gpu_status status = query(
            KEYSEARCHER_GPU_PROVIDER_ABI_V2, &table, sizeof(table), error.data(),
            error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            return rejected(path, query_error_detail(error, "ABI v2"));
        }
        validate_gpu_provider(table);
        std::optional<keysearcher_gpu_performance_provider_v2> performance;
        if (const std::optional<PerformanceProviderQuery> performance_query =
                performance_query_symbol(library.get())) {
            keysearcher_gpu_performance_provider_v2 performance_table{};
            error.fill('\0');
            keysearcher_gpu_status performance_status =
                (*performance_query)(
                    KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2,
                    &performance_table, sizeof(performance_table),
                    error.data(), error.size());
            if (performance_status == KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT) {
                keysearcher_gpu_performance_provider_v1 legacy_table{};
                error.fill('\0');
                performance_status = (*performance_query)(
                    KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1,
                    &legacy_table, sizeof(legacy_table), error.data(),
                    error.size());
                if (performance_status == KEYSEARCHER_GPU_STATUS_OK) {
                    if (legacy_table.struct_size < sizeof(legacy_table) ||
                        legacy_table.abi_version !=
                            KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 ||
                        legacy_table.enumerate_variant == nullptr ||
                        legacy_table.create_variant_device == nullptr) {
                        throw std::runtime_error(
                            "GPU performance-provider ABI v1 table is incomplete");
                    }
                    performance_table =
                        keysearcher_gpu_performance_provider_v2{
                            sizeof(performance_table),
                            KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1,
                            legacy_table.enumerate_variant,
                            legacy_table.create_variant_device,
                            nullptr,
                            nullptr,
                        };
                }
            }
            if (performance_status != KEYSEARCHER_GPU_STATUS_OK) {
                throw std::runtime_error(
                    "performance-provider ABI query failed (provider_status=" +
                    std::to_string(performance_status) + "): " +
                    query_error_detail(error, "performance ABI v2/v1"));
            }
            if (performance_table.struct_size < sizeof(performance_table) ||
                (performance_table.abi_version !=
                     KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 &&
                 performance_table.abi_version !=
                     KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2) ||
                performance_table.enumerate_variant == nullptr ||
                performance_table.create_variant_device == nullptr ||
                (performance_table.abi_version ==
                     KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2 &&
                 (performance_table.describe_variant == nullptr ||
                  performance_table.benchmark_variant == nullptr))) {
                throw std::runtime_error(
                    "GPU performance-provider ABI table is incomplete");
            }
            performance = performance_table;
        }
        return ProviderLibraryLoadResult{
            ProviderLibraryStatus::loaded,
            GpuProviderInstance{table, performance, std::move(library)},
            {},
        };
    } catch (const std::system_error& error) {
        if (error.code().value() == ENOENT) {
            return ProviderLibraryLoadResult{
                ProviderLibraryStatus::absent, std::nullopt, {}};
        }
        return rejected(path, error.what());
    } catch (const std::exception& error) {
        return rejected(path, error.what());
    }
}

}  // namespace keysearcher
