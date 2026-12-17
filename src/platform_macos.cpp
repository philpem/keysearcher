/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * macOS implementations of worker operating-system services. This boundary
 * owns Darwin process, filesystem and hardware-discovery APIs so the worker's
 * orchestration and search code remain platform-neutral. State and diagnostic
 * files are created without following links and with owner-only permissions;
 * Metal device ownership belongs to the separate GPU provider.
 */
#include "platform.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {

volatile sig_atomic_t shutdown_signal_count = 0;
std::atomic<unsigned> internal_shutdown_request{0U};

void handle_shutdown_signal(int)
{
    const int saved_error = errno;
    if (shutdown_signal_count == 0) {
        shutdown_signal_count = 1;
        constexpr char message[] =
            "\nShutdown requested; finishing current work. Signal again to abandon it.\n";
        const ssize_t write_result =
            write(STDERR_FILENO, message, sizeof(message) - 1U);
        (void)write_result;
    } else {
        shutdown_signal_count = 2;
        constexpr char message[] =
            "\nSecond shutdown request received; abandoning current work safely.\n";
        const ssize_t write_result =
            write(STDERR_FILENO, message, sizeof(message) - 1U);
        (void)write_result;
    }
    errno = saved_error;
}

std::optional<std::string> sysctl_string(const char* name)
{
    std::size_t size = 0U;
    if (sysctlbyname(name, nullptr, &size, nullptr, 0U) != 0 || size == 0U) {
        return std::nullopt;
    }
    std::string value(size, '\0');
    if (sysctlbyname(name, value.data(), &size, nullptr, 0U) != 0) {
        return std::nullopt;
    }
    value.resize(size);
    if (!value.empty() && value.back() == '\0') {
        value.pop_back();
    }
    return value.empty() ? std::nullopt
                         : std::optional<std::string>(std::move(value));
}

std::optional<unsigned> sysctl_unsigned(const char* name)
{
    std::uint32_t value = 0U;
    std::size_t size = sizeof(value);
    if (sysctlbyname(name, &value, &size, nullptr, 0U) != 0 ||
        size != sizeof(value)) {
        return std::nullopt;
    }
    return static_cast<unsigned>(value);
}

void write_all(int descriptor, const std::string& contents,
               const std::filesystem::path& path)
{
    std::size_t offset = 0U;
    while (offset < contents.size()) {
        const ssize_t count =
            write(descriptor, contents.data() + offset, contents.size() - offset);
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("cannot write diagnostic bundle " +
                                     path.string() + ": " +
                                     std::strerror(errno));
        }
        offset += static_cast<std::size_t>(count);
    }
}

}  // namespace

namespace keysearcher::platform {

std::string cpu_model_name()
{
    if (const auto brand = sysctl_string("machdep.cpu.brand_string")) {
        return *brand;
    }
    if (const auto model = sysctl_string("hw.model")) {
        return *model;
    }
    return "Apple CPU";
}

void install_shutdown_handlers()
{
    struct sigaction action {};
    action.sa_handler = handle_shutdown_signal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_RESTART;

    struct sigaction previous_interrupt {};
    if (sigaction(SIGINT, &action, &previous_interrupt) != 0) {
        throw std::runtime_error(std::string("cannot install SIGINT handler: ") +
                                 std::strerror(errno));
    }
    if (sigaction(SIGTERM, &action, nullptr) != 0) {
        const int saved_error = errno;
        (void)sigaction(SIGINT, &previous_interrupt, nullptr);
        throw std::runtime_error(std::string("cannot install SIGTERM handler: ") +
                                 std::strerror(saved_error));
    }
}

ShutdownRequest shutdown_request() noexcept
{
    const unsigned internal =
        internal_shutdown_request.load(std::memory_order_relaxed);
    if (shutdown_signal_count >= 2 || internal >= 2U) {
        return ShutdownRequest::abandon;
    }
    if (shutdown_signal_count == 1 || internal == 1U) {
        return ShutdownRequest::drain;
    }
    return ShutdownRequest::none;
}

void request_shutdown(ShutdownRequest request) noexcept
{
    const unsigned requested = static_cast<unsigned>(request);
    unsigned current = internal_shutdown_request.load(std::memory_order_relaxed);
    while (current < requested &&
           !internal_shutdown_request.compare_exchange_weak(
               current, requested, std::memory_order_relaxed)) {
    }
}

void secure_random(void* destination, std::size_t size)
{
    arc4random_buf(destination, size);
}

void apply_cpu_priority(bool idle_priority)
{
    if (idle_priority && setpriority(PRIO_PROCESS, 0, 19) != 0) {
        throw std::runtime_error(std::string("cannot set idle CPU priority: ") +
                                 std::strerror(errno));
    }
}

void prepare_private_state_directory(const std::filesystem::path& path)
{
    struct stat metadata {};
    if (lstat(path.c_str(), &metadata) != 0) {
        if (errno != ENOENT) {
            throw std::runtime_error("cannot inspect worker state directory " +
                                     path.string() + ": " +
                                     std::strerror(errno));
        }
        if (!path.parent_path().empty()) {
            std::error_code directory_error;
            std::filesystem::create_directories(path.parent_path(),
                                                directory_error);
            if (directory_error) {
                throw std::runtime_error(
                    "cannot create parent of worker state directory " +
                    path.string() + ": " + directory_error.message());
            }
        }
        if (mkdir(path.c_str(), S_IRWXU) != 0) {
            throw std::runtime_error("cannot create worker state directory " +
                                     path.string() + ": " +
                                     std::strerror(errno));
        }
        return;
    }
    if (!S_ISDIR(metadata.st_mode) || (metadata.st_mode & 0077) != 0) {
        throw std::runtime_error(
            "worker state directory must be accessible only by its owner: " +
            path.string());
    }
}

bool requires_private_state_directory()
{
    return false;
}

bool cpu_supports_avx2()
{
    /* The initial macOS product is arm64-only. If Intel support is admitted
     * later, its SIMD selection belongs in a separately qualified build path. */
    return false;
}

DiagnosticSystemInformation diagnostic_system_information()
{
    struct utsname information {};
    if (uname(&information) != 0) {
        throw std::runtime_error(std::string("uname failed: ") +
                                 std::strerror(errno));
    }
    return DiagnosticSystemInformation{
        "macOS", information.release, information.machine, "dyld"};
}

std::filesystem::path default_state_directory()
{
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') {
        throw std::runtime_error(
            "cannot choose a default state directory: HOME is not set; "
            "specify --state-dir");
    }
    const std::filesystem::path base(home);
    if (!base.is_absolute()) {
        throw std::runtime_error(
            "cannot choose a default state directory: HOME is not absolute; "
            "specify --state-dir");
    }
    return base / "Library" / "Application Support" / "keysearcher";
}

CpuTopology available_cpu_topology()
{
    const unsigned logical =
        sysctl_unsigned("hw.logicalcpu").value_or(
            std::thread::hardware_concurrency());
    const unsigned physical = sysctl_unsigned("hw.physicalcpu").value_or(0U);
    return CpuTopology{logical, physical};
}

void write_private_file_exclusive(const std::filesystem::path& path,
                                  const std::string& contents)
{
    int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL |
                                          O_CLOEXEC | O_NOFOLLOW,
                          S_IRUSR | S_IWUSR);
    if (descriptor < 0) {
        throw std::runtime_error("cannot create diagnostic bundle " +
                                 path.string() + ": " +
                                 std::strerror(errno));
    }
    try {
        write_all(descriptor, contents, path);
        if (fsync(descriptor) != 0) {
            throw std::runtime_error("cannot sync diagnostic bundle " +
                                     path.string() + ": " +
                                     std::strerror(errno));
        }
        const int descriptor_to_close = descriptor;
        descriptor = -1;
        if (close(descriptor_to_close) != 0) {
            throw std::runtime_error("cannot close diagnostic bundle " +
                                     path.string() + ": " +
                                     std::strerror(errno));
        }
    } catch (...) {
        const int saved_error = errno;
        if (descriptor >= 0) {
            (void)close(descriptor);
        }
        (void)unlink(path.c_str());
        errno = saved_error;
        throw;
    }
}

}  // namespace keysearcher::platform
