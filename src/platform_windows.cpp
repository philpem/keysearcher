/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Win32 worker services. State directories receive a protected owner-only ACL;
 * all SQLite databases, journals and node credentials created below them inherit
 * that boundary.
 */
#include "platform.hpp"

#include "windows_security.hpp"

#include <bcrypt.h>
#include <intrin.h>
#include <windows.h>

#include <limits>
#include <stdexcept>

namespace keysearcher::platform {

void secure_random(void* destination, std::size_t size)
{
    if (size > static_cast<std::size_t>(std::numeric_limits<ULONG>::max())) {
        throw std::length_error("secure random request exceeds Win32 limit");
    }
    const NTSTATUS status = BCryptGenRandom(
        nullptr, static_cast<PUCHAR>(destination), static_cast<ULONG>(size),
        BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (status < 0) {
        throw std::runtime_error("BCryptGenRandom failed with NTSTATUS " +
                                 std::to_string(status));
    }
}

void apply_cpu_priority(bool idle_priority)
{
    if (idle_priority &&
        SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS) == FALSE) {
        throw std::runtime_error("cannot set idle CPU priority: " +
                                 windows_security::error_message(GetLastError()));
    }
}

void prepare_private_state_directory(const std::filesystem::path& path)
{
    windows_security::OwnerOnlySecurityAttributes security(true);
    if (CreateDirectoryW(path.c_str(), security.get()) == FALSE) {
        const DWORD error = GetLastError();
        if (error != ERROR_ALREADY_EXISTS) {
            throw std::runtime_error("cannot create worker state directory " +
                                     path.string() + ": " +
                                     windows_security::error_message(error));
        }
    }
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES ||
        (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0U ||
        (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0U) {
        throw std::runtime_error(
            "worker state path must be a non-reparse directory: " + path.string());
    }
    windows_security::protect_owner_only(path, true);
}

bool requires_private_state_directory()
{
    /* SQLite creates journals through its own Win32 VFS. Requiring the state
     * directory lets one protected ACL cover the database and every sidecar,
     * including the interval between sidecar creation and first access. */
    return true;
}

bool cpu_supports_avx2()
{
    int registers[4]{};
    __cpuid(registers, 1);
    constexpr int kOsxsave = 1 << 27;
    constexpr int kAvx = 1 << 28;
    if ((registers[2] & (kOsxsave | kAvx)) != (kOsxsave | kAvx) ||
        (_xgetbv(0) & 0x6U) != 0x6U) {
        return false;
    }
    __cpuidex(registers, 7, 0);
    constexpr int kAvx2 = 1 << 5;
    return (registers[1] & kAvx2) != 0;
}

}  // namespace keysearcher::platform
