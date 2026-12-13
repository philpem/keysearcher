/* SPDX-License-Identifier: GPL-3.0-or-later */
#include "worker_state_security.hpp"

#include <sys/stat.h>

#include <cerrno>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace keysearcher {
namespace {

std::mutex umask_mutex;
unsigned umask_users = 0;
mode_t saved_umask = 0;

void acquire_restrictive_umask()
{
    const std::lock_guard<std::mutex> lock(umask_mutex);
    if (umask_users == 0U) {
        saved_umask = umask(0077);
    }
    ++umask_users;
}

void release_restrictive_umask() noexcept
{
    const std::lock_guard<std::mutex> lock(umask_mutex);
    if (umask_users == 0U) {
        return;
    }
    --umask_users;
    if (umask_users == 0U) {
        umask(saved_umask);
    }
}

}  // namespace

WorkerStateSecurity::WorkerStateSecurity(const std::filesystem::path& path)
{
    struct stat metadata {};
    if (lstat(path.c_str(), &metadata) != 0) {
        if (errno != ENOENT) {
            throw std::runtime_error("cannot inspect worker state " + path.string() +
                                     ": " + std::strerror(errno));
        }
    } else if (!S_ISREG(metadata.st_mode) || (metadata.st_mode & 0077) != 0) {
        throw std::runtime_error(
            "worker state must be a regular file accessible only by its owner: " +
            path.string());
    }
    /* SQLite may create WAL and shared-memory sidecars during any transaction.
     * Retain the process mask until the database closes. */
    acquire_restrictive_umask();
    process_mask_active_ = true;
}

WorkerStateSecurity::~WorkerStateSecurity()
{
    if (process_mask_active_) {
        release_restrictive_umask();
    }
}

void WorkerStateSecurity::protect_opened_file(const std::filesystem::path& path)
{
    if (chmod(path.c_str(), S_IRUSR | S_IWUSR) != 0) {
        throw std::runtime_error("cannot protect worker state " + path.string() +
                                 ": " + std::strerror(errno));
    }
}

}  // namespace keysearcher
