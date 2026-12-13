/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Win32 access-control helpers for durable worker state. Files receive a
 * protected Owner Rights access-control entry. State directories additionally
 * propagate that entry to files and subdirectories so SQLite journals are
 * private from the instant its VFS creates them.
 */
#include "windows_security.hpp"

#include <aclapi.h>
#include <sddl.h>

#include <stdexcept>

namespace keysearcher::windows_security {
namespace {

constexpr wchar_t kOwnerOnlyDacl[] = L"D:P(A;;FA;;;OW)";
constexpr wchar_t kInheritableOwnerOnlyDacl[] = L"D:P(A;OICI;FA;;;OW)";

}  // namespace

std::string error_message(DWORD code)
{
    char* message = nullptr;
    const DWORD size = FormatMessageA(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
            FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, code, 0, reinterpret_cast<char*>(&message), 0, nullptr);
    const std::string result = size == 0U || message == nullptr
        ? "Win32 error " + std::to_string(code)
        : std::string(message, size);
    LocalFree(message);
    return result;
}

OwnerOnlySecurityAttributes::OwnerOnlySecurityAttributes(bool inherit_children)
{
    if (ConvertStringSecurityDescriptorToSecurityDescriptorW(
            inherit_children ? kInheritableOwnerOnlyDacl : kOwnerOnlyDacl,
            SDDL_REVISION_1, &descriptor_, nullptr) == FALSE) {
        throw std::runtime_error("cannot construct owner-only state ACL: " +
                                 error_message(GetLastError()));
    }
    attributes_.nLength = sizeof(attributes_);
    attributes_.lpSecurityDescriptor = descriptor_;
    attributes_.bInheritHandle = FALSE;
}

OwnerOnlySecurityAttributes::~OwnerOnlySecurityAttributes()
{
    LocalFree(descriptor_);
}

SECURITY_ATTRIBUTES* OwnerOnlySecurityAttributes::get()
{
    return &attributes_;
}

void protect_owner_only(const std::filesystem::path& path,
                        bool inherit_children)
{
    OwnerOnlySecurityAttributes security(inherit_children);
    BOOL present = FALSE;
    BOOL defaulted = FALSE;
    PACL dacl = nullptr;
    if (GetSecurityDescriptorDacl(
            security.get()->lpSecurityDescriptor, &present, &dacl, &defaulted) ==
            FALSE || present == FALSE) {
        throw std::runtime_error("cannot inspect owner-only state ACL");
    }
    const DWORD status = SetNamedSecurityInfoW(
        const_cast<wchar_t*>(path.c_str()), SE_FILE_OBJECT,
        DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, nullptr,
        nullptr, dacl, nullptr);
    if (status != ERROR_SUCCESS) {
        throw std::runtime_error("cannot protect state path " + path.string() +
                                 ": " + error_message(status));
    }
}

void require_plain_file_attributes(DWORD attributes,
                                   const std::filesystem::path& path,
                                   const char* description)
{
    if ((attributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT |
                       FILE_ATTRIBUTE_DEVICE)) != 0U) {
        throw std::runtime_error(std::string(description) +
                                 " must be a regular, non-reparse file: " +
                                 path.string());
    }
}

}  // namespace keysearcher::windows_security
