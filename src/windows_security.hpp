/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small Win32 security helpers shared by node identity and SQLite state. The
 * protected discretionary access-control list grants full access only to the
 * object owner, matching the owner-only POSIX state contract.
 */
#ifndef KEYSEARCHER_WINDOWS_SECURITY_HPP
#define KEYSEARCHER_WINDOWS_SECURITY_HPP

#include <windows.h>

#include <filesystem>
#include <string>

namespace keysearcher::windows_security {

class OwnerOnlySecurityAttributes {
public:
    explicit OwnerOnlySecurityAttributes(bool inherit_children = false);
    ~OwnerOnlySecurityAttributes();

    SECURITY_ATTRIBUTES* get();

    OwnerOnlySecurityAttributes(const OwnerOnlySecurityAttributes&) = delete;
    OwnerOnlySecurityAttributes& operator=(const OwnerOnlySecurityAttributes&) =
        delete;

private:
    PSECURITY_DESCRIPTOR descriptor_ = nullptr;
    SECURITY_ATTRIBUTES attributes_{};
};

std::string error_message(DWORD code);
void protect_owner_only(const std::filesystem::path& path,
                        bool inherit_children = false);
void require_plain_file_attributes(DWORD attributes,
                                   const std::filesystem::path& path,
                                   const char* description);

}  // namespace keysearcher::windows_security

#endif
