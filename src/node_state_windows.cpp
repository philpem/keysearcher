/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Win32 owner-only shared node identity. Handles are opened without delete or
 * write sharing and with reparse-point traversal disabled, so verification and
 * I/O apply to the same filesystem object. CREATE_NEW preserves the concurrent
 * first-start contract used by the platform-independent caller.
 */
#include "node_state.hpp"

#include "windows_security.hpp"

#include <windows.h>

#include <array>
#include <stdexcept>
#include <string_view>

namespace keysearcher {
namespace {

constexpr std::string_view kHeader = "keysearcher-node-v1\n";
constexpr std::size_t kMaximumIdentityBytes = 256U;

class FileHandle {
public:
    explicit FileHandle(HANDLE handle) : handle_(handle) {}
    ~FileHandle()
    {
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
        }
    }
    HANDLE get() const { return handle_; }
    void delete_on_close(const std::filesystem::path& path)
    {
        FILE_DISPOSITION_INFO disposition{};
        disposition.DeleteFile = TRUE;
        if (SetFileInformationByHandle(handle_, FileDispositionInfo,
                                       &disposition, sizeof(disposition)) == FALSE) {
            throw std::runtime_error(
                "cannot discard incomplete node identity " + path.string() +
                ": " + windows_security::error_message(GetLastError()));
        }
    }
    FileHandle(const FileHandle&) = delete;
    FileHandle& operator=(const FileHandle&) = delete;

private:
    HANDLE handle_;
};

void verify_handle(HANDLE handle, const std::filesystem::path& path)
{
    BY_HANDLE_FILE_INFORMATION information{};
    if (GetFileInformationByHandle(handle, &information) == FALSE) {
        throw std::runtime_error("cannot inspect open node identity " +
                                 path.string() + ": " +
                                 windows_security::error_message(GetLastError()));
    }
    windows_security::require_plain_file_attributes(
        information.dwFileAttributes, path, "node identity");
}

NodeIdentity parse_identity(std::string_view contents,
                            const std::filesystem::path& path)
{
    if (contents.substr(0, kHeader.size()) != kHeader) {
        throw std::runtime_error("node identity has an invalid header: " +
                                 path.string());
    }
    contents.remove_prefix(kHeader.size());
    const std::size_t node_end = contents.find('\n');
    if (node_end == std::string_view::npos) {
        throw std::runtime_error("node identity omits its credential: " +
                                 path.string());
    }
    const std::string node_id(contents.substr(0, node_end));
    contents.remove_prefix(node_end + 1U);
    const std::size_t credential_end = contents.find('\n');
    if (credential_end == std::string_view::npos ||
        credential_end + 1U != contents.size()) {
        throw std::runtime_error("node identity has invalid trailing data: " +
                                 path.string());
    }
    const std::string credential(contents.substr(0, credential_end));
    if (node_id.empty() || credential.empty()) {
        throw std::runtime_error("node identity contains an empty field: " +
                                 path.string());
    }
    return NodeIdentity{node_id, credential};
}

}  // namespace

std::optional<NodeIdentity> load_node_identity(const std::filesystem::path& path)
{
    const DWORD attributes = GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        const DWORD error = GetLastError();
        if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) {
            return std::nullopt;
        }
        throw std::runtime_error("cannot inspect node identity " + path.string() +
                                 ": " + windows_security::error_message(error));
    }
    windows_security::require_plain_file_attributes(
        attributes, path, "node identity");
    FileHandle file(CreateFileW(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (file.get() == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open node identity " + path.string() +
                                 ": " +
                                 windows_security::error_message(GetLastError()));
    }
    verify_handle(file.get(), path);
    std::array<char, kMaximumIdentityBytes + 1U> buffer{};
    DWORD count = 0;
    if (ReadFile(file.get(), buffer.data(), static_cast<DWORD>(buffer.size()),
                 &count, nullptr) == FALSE) {
        throw std::runtime_error("cannot read node identity " + path.string() +
                                 ": " +
                                 windows_security::error_message(GetLastError()));
    }
    if (count == buffer.size()) {
        throw std::runtime_error("node identity is too large: " + path.string());
    }
    return parse_identity(std::string_view(buffer.data(), count), path);
}

void create_node_identity(const std::filesystem::path& path,
                          const NodeIdentity& identity)
{
    if (identity.node_id.empty() || identity.credential.empty() ||
        identity.node_id.find('\n') != std::string::npos ||
        identity.credential.find('\n') != std::string::npos) {
        throw std::invalid_argument("node identity fields must be non-empty lines");
    }
    const std::string contents = std::string(kHeader) + identity.node_id + "\n" +
                                 identity.credential + "\n";
    if (contents.size() > kMaximumIdentityBytes) {
        throw std::length_error("node identity exceeds the fixed-format limit");
    }
    windows_security::OwnerOnlySecurityAttributes security;
    FileHandle file(CreateFileW(
        path.c_str(), GENERIC_WRITE | DELETE, 0, security.get(), CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr));
    if (file.get() == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot create node identity " + path.string() +
                                 ": " +
                                 windows_security::error_message(GetLastError()));
    }
    try {
        DWORD written = 0;
        const DWORD expected = static_cast<DWORD>(contents.size());
        if (WriteFile(file.get(), contents.data(), expected, &written, nullptr) ==
            FALSE) {
            throw std::runtime_error("cannot write node identity " + path.string() +
                                     ": " + windows_security::error_message(
                                                   GetLastError()));
        }
        if (written != expected) {
            throw std::runtime_error("short write while creating node identity " +
                                     path.string());
        }
        if (FlushFileBuffers(file.get()) == FALSE) {
            throw std::runtime_error("cannot sync node identity " + path.string() +
                                     ": " + windows_security::error_message(
                                                   GetLastError()));
        }
    } catch (...) {
        file.delete_on_close(path);
        throw;
    }
}

}  // namespace keysearcher
