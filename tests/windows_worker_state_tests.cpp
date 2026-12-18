/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Windows recovery and filesystem-boundary tests for worker state. They reopen
 * durable values, verify protected ACL inheritance and prove that node and
 * SQLite state reject reparse-point indirection.
 */
#include "node_state.hpp"
#include "platform.hpp"
#include "worker_state.hpp"

#include <aclapi.h>
#include <windows.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {

class TemporaryDirectory {
public:
    TemporaryDirectory()
    {
        std::array<unsigned char, 8> suffix{};
        keysearcher::platform::secure_random(suffix.data(), suffix.size());
        std::string name = "keysearcher-state-";
        static constexpr char hex[] = "0123456789abcdef";
        for (unsigned char byte : suffix) {
            name.push_back(hex[byte >> 4U]);
            name.push_back(hex[byte & 0x0FU]);
        }
        path_ = std::filesystem::temp_directory_path() / name;
        keysearcher::platform::prepare_private_state_directory(path_);
    }

    ~TemporaryDirectory()
    {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

bool has_protected_dacl(const std::filesystem::path& path)
{
    PSECURITY_DESCRIPTOR descriptor = nullptr;
    const DWORD status = GetNamedSecurityInfoW(
        const_cast<wchar_t*>(path.c_str()), SE_FILE_OBJECT,
        DACL_SECURITY_INFORMATION, nullptr, nullptr, nullptr, nullptr,
        &descriptor);
    if (status != ERROR_SUCCESS) {
        throw std::runtime_error("cannot inspect state ACL");
    }
    SECURITY_DESCRIPTOR_CONTROL control{};
    DWORD revision = 0;
    const BOOL inspected =
        GetSecurityDescriptorControl(descriptor, &control, &revision);
    LocalFree(descriptor);
    if (inspected == FALSE) {
        throw std::runtime_error("cannot inspect state ACL control bits");
    }
    return (control & SE_DACL_PROTECTED) != 0U;
}

bool test_recovery_and_acl()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path node_path = temporary.path() / "node.identity";
    const std::filesystem::path database_path = temporary.path() / "worker.db";
    const keysearcher::NodeIdentity node{"node", "credential"};
    keysearcher::create_node_identity(node_path, node);
    const auto recovered_node = keysearcher::load_node_identity(node_path);
    if (!recovered_node || recovered_node->credential != node.credential ||
        !has_protected_dacl(temporary.path()) || !has_protected_dacl(node_path)) {
        std::cerr << "Windows node identity or ACL did not survive reopen\n";
        return false;
    }

    const keysearcher::WorkerIdentity identity{
        "node", "executor", "credential", "cpu"};
    {
        keysearcher::WorkerState state(database_path);
        state.store_identity(identity);
    }
    const keysearcher::WorkerState reopened(database_path);
    const auto recovered_identity = reopened.identity();
    if (!recovered_identity ||
        recovered_identity->credential != identity.credential ||
        !has_protected_dacl(database_path)) {
        std::cerr << "Windows worker database or ACL did not survive reopen\n";
        return false;
    }
    return true;
}

bool test_utf8_database_path()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path database_path =
        temporary.path() / L"worker-\u00e9.db";
    const keysearcher::WorkerIdentity identity{
        "node", "executor", "credential", "cpu"};
    {
        keysearcher::WorkerState state(database_path);
        state.store_identity(identity);
    }
    const keysearcher::WorkerState reopened(database_path);
    const auto recovered = reopened.identity();
    if (!recovered || recovered->credential != identity.credential) {
        std::cerr << "Windows worker state did not reopen a UTF-8 database path\n";
        return false;
    }
    return true;
}

bool create_file_symlink(const std::filesystem::path& target,
                         const std::filesystem::path& link)
{
    constexpr DWORD kAllowUnprivilegedCreate = 0x2U;
    return CreateSymbolicLinkW(link.c_str(), target.c_str(),
                               kAllowUnprivilegedCreate) != FALSE;
}

bool test_reparse_points_rejected()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path target = temporary.path() / "target";
    {
        const keysearcher::WorkerState state(target);
    }
    const std::filesystem::path node_link = temporary.path() / "node.identity";
    const std::filesystem::path database_link = temporary.path() / "worker.db";
    if (!create_file_symlink(target, node_link) ||
        !create_file_symlink(target, database_link)) {
        throw std::runtime_error("cannot create Windows reparse-point fixture");
    }
    try {
        static_cast<void>(keysearcher::load_node_identity(node_link));
        std::cerr << "Windows node identity accepted a reparse point\n";
        return false;
    } catch (const std::runtime_error&) {
    }
    try {
        const keysearcher::WorkerState state(database_link);
        std::cerr << "Windows worker database accepted a reparse point\n";
        return false;
    } catch (const std::runtime_error&) {
    }
    return true;
}

}  // namespace

int main()
{
    try {
        if (!test_recovery_and_acl() || !test_utf8_database_path() ||
            !test_reparse_points_rejected()) {
            return EXIT_FAILURE;
        }
        std::cout << "keysearcher Windows worker-state tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Windows worker-state test setup failed: " << error.what()
                  << '\n';
        return EXIT_FAILURE;
    }
}
