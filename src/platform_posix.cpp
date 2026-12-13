/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Linux implementations of worker operating-system services. State
 * directories reject links and broad permissions because they contain bearer
 * credentials and SQLite journal files as well as the main databases.
 */
#include "platform.hpp"

#include <sys/random.h>
#include <sys/resource.h>
#include <sys/stat.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace keysearcher::platform {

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

}  // namespace keysearcher::platform
