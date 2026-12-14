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
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace {

volatile sig_atomic_t shutdown_signal_count = 0;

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

}  // namespace

namespace keysearcher::platform {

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
    if (shutdown_signal_count >= 2) {
        return ShutdownRequest::abandon;
    }
    if (shutdown_signal_count == 1) {
        return ShutdownRequest::drain;
    }
    return ShutdownRequest::none;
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
