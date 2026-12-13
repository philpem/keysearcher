/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * SQLite opens files through its own Win32 VFS, so the containing state
 * directory is the primary anti-race boundary. This guard also rejects
 * reparse/device paths and reapplies an owner-only protected DACL to the main
 * database after SQLite opens it.
 */
#include "worker_state_security.hpp"

#include "windows_security.hpp"

#include <windows.h>

#include <stdexcept>

namespace keysearcher {

WorkerStateSecurity::WorkerStateSecurity(const std::filesystem::path& path)
{
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        const DWORD error = GetLastError();
        if (error != ERROR_FILE_NOT_FOUND && error != ERROR_PATH_NOT_FOUND) {
            throw std::runtime_error("cannot inspect worker state " + path.string() +
                                     ": " +
                                     windows_security::error_message(error));
        }
        return;
    }
    windows_security::require_plain_file_attributes(
        attributes, path, "worker state");
}

WorkerStateSecurity::~WorkerStateSecurity() = default;

void WorkerStateSecurity::protect_opened_file(const std::filesystem::path& path)
{
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        throw std::runtime_error("cannot inspect opened worker state " +
                                 path.string() + ": " +
                                 windows_security::error_message(GetLastError()));
    }
    windows_security::require_plain_file_attributes(
        attributes, path, "worker state");
    windows_security::protect_owner_only(path);
}

}  // namespace keysearcher
