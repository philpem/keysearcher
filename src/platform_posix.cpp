/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Linux implementations of worker operating-system services. State
 * directories reject links and broad permissions because they contain bearer
 * credentials and SQLite journal files as well as the main databases.
 */
#include "platform.hpp"

#include <fcntl.h>
#include <gnu/libc-version.h>
#include <signal.h>
#include <sched.h>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>

#if defined(__x86_64__)
#include <cpuid.h>
#endif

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

std::optional<unsigned> read_topology_value(const std::filesystem::path& path)
{
    std::ifstream input(path);
    unsigned value = 0U;
    if (!(input >> value)) {
        return std::nullopt;
    }
    return value;
}

}  // namespace

namespace keysearcher::platform {

std::string cpu_model_name()
{
#if defined(__x86_64__)
    unsigned maximum_leaf = __get_cpuid_max(0x80000000U, nullptr);
    if (maximum_leaf >= 0x80000004U) {
        std::array<unsigned, 12U> words{};
        for (unsigned index = 0U; index < 3U; ++index) {
            unsigned* output = words.data() + index * 4U;
            __get_cpuid(0x80000002U + index, &output[0], &output[1],
                        &output[2], &output[3]);
        }
        const char* text = reinterpret_cast<const char*>(words.data());
        std::string model(text, words.size() * sizeof(unsigned));
        const std::size_t terminator = model.find('\0');
        if (terminator != std::string::npos) {
            model.resize(terminator);
        }
        return model;
    }
#endif
    return "Host CPU";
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
    auto* bytes = static_cast<unsigned char*>(destination);
    std::size_t offset = 0;
    while (offset < size) {
        const ssize_t received = getrandom(bytes + offset, size - offset, 0);
        if (received < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error(std::string("getrandom failed: ") +
                                     std::strerror(errno));
        }
        offset += static_cast<std::size_t>(received);
    }
}

void apply_cpu_priority(bool idle_priority)
{
    if (!idle_priority) {
        return;
    }
    /* Linux threads inherit their creator's nice value. Apply it before the
     * backend creates worker threads. */
    if (setpriority(PRIO_PROCESS, 0, 19) != 0) {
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
                                     path.string() + ": " + std::strerror(errno));
        }
        if (!path.parent_path().empty()) {
            std::error_code directory_error;
            std::filesystem::create_directories(path.parent_path(), directory_error);
            if (directory_error) {
                throw std::runtime_error(
                    "cannot create parent of worker state directory " +
                    path.string() + ": " + directory_error.message());
            }
        }
        if (mkdir(path.c_str(), S_IRWXU) != 0) {
            throw std::runtime_error("cannot create worker state directory " +
                                     path.string() + ": " + std::strerror(errno));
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
    return __builtin_cpu_supports("avx2") != 0;
}

DiagnosticSystemInformation diagnostic_system_information()
{
    struct utsname information {};
    if (uname(&information) != 0) {
        throw std::runtime_error(std::string("uname failed: ") +
                                 std::strerror(errno));
    }
    return DiagnosticSystemInformation{
        information.sysname, information.release, information.machine,
        std::string("glibc ") + gnu_get_libc_version()};
}

std::filesystem::path default_state_directory()
{
    const char* xdg_state_home = std::getenv("XDG_STATE_HOME");
    if (xdg_state_home != nullptr && *xdg_state_home != '\0') {
        const std::filesystem::path base(xdg_state_home);
        if (!base.is_absolute()) {
            throw std::runtime_error("XDG_STATE_HOME must be an absolute path");
        }
        return base / "keysearcher";
    }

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
    return base / ".local" / "state" / "keysearcher";
}

CpuTopology available_cpu_topology()
{
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0) {
        return CpuTopology{std::thread::hardware_concurrency(), 0U};
    }

    unsigned logical_processors = 0U;
    bool topology_complete = true;
    std::set<std::pair<unsigned, unsigned>> cores;
    for (unsigned cpu = 0U; cpu < static_cast<unsigned>(CPU_SETSIZE); ++cpu) {
        if (CPU_ISSET(cpu, &affinity) == 0) {
            continue;
        }
        ++logical_processors;
        const std::filesystem::path topology =
            std::filesystem::path("/sys/devices/system/cpu") /
            ("cpu" + std::to_string(cpu)) / "topology";
        const std::optional<unsigned> package =
            read_topology_value(topology / "physical_package_id");
        const std::optional<unsigned> core =
            read_topology_value(topology / "core_id");
        if (!package || !core) {
            topology_complete = false;
            continue;
        }
        cores.emplace(*package, *core);
    }
    if (logical_processors == 0U) {
        logical_processors = std::thread::hardware_concurrency();
    }
    return CpuTopology{
        logical_processors,
        topology_complete ? static_cast<unsigned>(cores.size()) : 0U};
}

void write_private_file_exclusive(const std::filesystem::path& path,
                                  const std::string& contents)
{
    int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL |
                                          O_CLOEXEC | O_NOFOLLOW,
                          S_IRUSR | S_IWUSR);
    if (descriptor < 0) {
        throw std::runtime_error("cannot create diagnostic bundle " +
                                 path.string() + ": " + std::strerror(errno));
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
