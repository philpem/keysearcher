/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Recovery and security-boundary tests for shared node identity and executor
 * SQLite state. These tests reopen files to distinguish durable state from
 * values retained accidentally in process memory, and verify that unsafe file
 * types are refused.
 */
#include "node_state.hpp"
#include "worker_state.hpp"

#include <sqlite3.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

class TemporaryDirectory {
public:
    TemporaryDirectory()
    {
        std::array<char, 64> path{};
        const std::string pattern =
            (std::filesystem::temp_directory_path() / "keysearcher-state-XXXXXX")
                .string();
        if (pattern.size() + 1U > path.size()) {
            throw std::runtime_error("temporary path template is too long");
        }
        std::copy(pattern.begin(), pattern.end(), path.begin());
        char* created = mkdtemp(path.data());
        if (created == nullptr) {
            throw std::runtime_error("cannot create worker-state test directory");
        }
        path_ = created;
    }

    ~TemporaryDirectory()
    {
        std::error_code error;
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path& path() const
    {
        return path_;
    }

    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

private:
    std::filesystem::path path_;
};

class UmaskRestore {
public:
    explicit UmaskRestore(mode_t mode) : mode_(mode)
    {
    }

    ~UmaskRestore()
    {
        umask(mode_);
    }

    UmaskRestore(const UmaskRestore&) = delete;
    UmaskRestore& operator=(const UmaskRestore&) = delete;

private:
    mode_t mode_;
};

bool test_recovery_and_idempotency()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path database = temporary.path() / "worker.db";
    const keysearcher::WorkerIdentity identity{
        "00000000-0000-4000-8000-000000000001",
        "00000000-0000-4000-8000-000000000002",
        "credential",
        "cpu",
    };
    const keysearcher::StoredAssignment assignment{
        "00000000-0000-4000-8000-000000000003",
        "00000000-0000-4000-8000-000000000004",
        "00000000-0000-4000-8000-000000000005",
        1U,
        1U,
        "2026-12-14T12:34:56+00:00",
        0U,
        1U,
        1U,
        60U,
        {0xEEU, 0xF6U, 0xB0U, 0x57U, 0xF9U, 0x2CU, 0x76U, 0x92U},
    };

    {
        keysearcher::WorkerState state(database);
        state.store_identity(identity);
        state.store_assignment(assignment);
        state.checkpoint(1U, 1U, 0U);
        const std::string key = state.idempotency_key(
            "completion", "POST", "/completion", "{}", "generated-key");
        if (key != "generated-key") {
            std::cerr << "new outbox operation returned the wrong key\n";
            return false;
        }
    }

    struct stat metadata {};
    if (stat(database.c_str(), &metadata) != 0 ||
        (metadata.st_mode & 0077) != 0) {
        std::cerr << "worker database is not restricted to its owner\n";
        return false;
    }

    keysearcher::WorkerState reopened(database);
    const auto recovered_identity = reopened.identity();
    const auto recovered_assignment = reopened.assignment();
    if (!recovered_identity || recovered_identity->credential != identity.credential ||
        recovered_identity->backend_kind != identity.backend_kind ||
        !recovered_assignment || recovered_assignment->groups_completed != 1U ||
        recovered_assignment->candidates_tested != 1U ||
        recovered_assignment->campaign_id != assignment.campaign_id ||
        recovered_assignment->campaign_version != assignment.campaign_version ||
        recovered_assignment->generator_version != assignment.generator_version ||
        recovered_assignment->lease_expires_at != assignment.lease_expires_at) {
        std::cerr << "worker identity or checkpoint did not survive database reopen\n";
        return false;
    }
    if (reopened.idempotency_key("completion", "POST", "/completion", "{}",
                                 "replacement-key") != "generated-key") {
        std::cerr << "pending operation did not retain its idempotency key\n";
        return false;
    }
    const auto pending = reopened.pending_operations();
    if (pending.size() != 1U || pending[0].operation != "completion" ||
        pending[0].idempotency_key != "generated-key" ||
        pending[0].method != "POST" || pending[0].path != "/completion" ||
        pending[0].body != "{}") {
        std::cerr << "outbox enumeration did not retain the exact request\n";
        return false;
    }
    try {
        static_cast<void>(reopened.idempotency_key(
            "completion", "POST", "/completion", "{\"changed\":true}",
            "replacement-key"));
        std::cerr << "outbox operation accepted conflicting request content\n";
        return false;
    } catch (const std::runtime_error&) {
    }
    reopened.complete_operation("completion");
    if (reopened.idempotency_key("completion", "POST", "/completion", "{}",
                                 "replacement-key") != "replacement-key") {
        std::cerr << "completed outbox operation was not removed\n";
        return false;
    }
    reopened.clear_assignment();
    if (reopened.assignment() || reopened.pending_operations().size() != 1U) {
        std::cerr << "assignment clearing affected unrelated durable state\n";
        return false;
    }
    return true;
}

bool test_utf8_database_path()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path database =
        temporary.path() / std::filesystem::path(u8"worker-\u00e9.db");
    const keysearcher::WorkerIdentity identity{
        "node", "executor", "credential", "cpu"};
    {
        keysearcher::WorkerState state(database);
        state.store_identity(identity);
    }
    const keysearcher::WorkerState reopened(database);
    const std::optional<keysearcher::WorkerIdentity> recovered =
        reopened.identity();
    if (!recovered || recovered->credential != identity.credential) {
        std::cerr << "worker state did not reopen a UTF-8 database path\n";
        return false;
    }
    return true;
}

bool test_assignment_evidence_recovery_and_ordering()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path database = temporary.path() / "evidence.db";
    const keysearcher::StoredAssignment assignment{
        "00000000-0000-4000-8000-000000000003",
        "00000000-0000-4000-8000-000000000004",
        "00000000-0000-4000-8000-000000000005", 1U, 1U,
        "2026-12-14T12:34:56+00:00", 0U, 2U, 2U, 60U,
        {0xEEU, 0xF6U, 0xB0U, 0x57U, 0xF9U, 0x2CU, 0x76U, 0x92U}};
    {
        keysearcher::WorkerState state(database);
        state.store_assignment(assignment);
        if (!state.persist_candidate(assignment.assignment_id, "01020304050607",
                                     "/candidates", "{\"key\":\"one\"}",
                                     "candidate-key") ||
            state.persist_candidate(assignment.assignment_id, "01020304050607",
                                    "/candidates", "{\"key\":\"one\"}",
                                    "other-key")) {
            std::cerr << "candidate evidence was not assignment-deduplicated\n";
            return false;
        }
        state.store_latest_heartbeat(assignment.assignment_id, "/heartbeat",
                                     "{\"groups_completed\":1}", "heartbeat-1");
        state.store_latest_heartbeat(assignment.assignment_id, "/heartbeat",
                                     "{\"groups_completed\":2}", "heartbeat-2");
        state.store_completion(assignment.assignment_id, "/completion",
                               "{\"outcome\":\"candidate_reported\"}",
                               "completion-key");
    }

    keysearcher::WorkerState reopened(database);
    const auto requests =
        reopened.pending_assignment_evidence(assignment.assignment_id);
    if (requests.size() != 3U ||
        requests[0].kind != keysearcher::AssignmentEvidenceKind::candidate ||
        requests[0].request.body != "{\"key\":\"one\"}" ||
        requests[0].request.idempotency_key != "candidate-key" ||
        requests[1].kind != keysearcher::AssignmentEvidenceKind::heartbeat ||
        requests[1].request.body != "{\"groups_completed\":2}" ||
        requests[1].request.idempotency_key != "heartbeat-2" ||
        requests[2].kind != keysearcher::AssignmentEvidenceKind::completion ||
        requests[2].request.body != "{\"outcome\":\"candidate_reported\"}" ||
        requests[2].request.idempotency_key != "completion-key") {
        std::cerr << "assignment evidence did not reopen exactly in send order\n";
        return false;
    }
    const auto stored = reopened.assignment();
    if (!stored || stored->candidates_found != 1U) {
        std::cerr << "durable candidate count was not deduplicated\n";
        return false;
    }
    reopened.acknowledge_assignment_evidence(requests[0].request.operation);
    const auto remaining =
        reopened.pending_assignment_evidence(assignment.assignment_id);
    if (remaining.size() != 2U) {
        std::cerr << "acknowledged evidence remained pending\n";
        return false;
    }
    reopened.clear_assignment();
    if (reopened.assignment() ||
        !reopened.pending_assignment_evidence(assignment.assignment_id).empty()) {
        std::cerr << "assignment clearing did not remove owned evidence\n";
        return false;
    }
    return true;
}

bool test_shared_node_identity()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path path = temporary.path() / "node.identity";
    const keysearcher::NodeIdentity identity{
        "00000000-0000-4000-8000-000000000001",
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFG",
    };
    keysearcher::create_node_identity(path, identity);
    const std::optional<keysearcher::NodeIdentity> recovered =
        keysearcher::load_node_identity(path);
    if (!recovered || recovered->node_id != identity.node_id ||
        recovered->credential != identity.credential) {
        std::cerr << "shared node identity did not survive file reopen\n";
        return false;
    }
    struct stat metadata {};
    if (stat(path.c_str(), &metadata) != 0 || (metadata.st_mode & 0077) != 0) {
        std::cerr << "shared node identity is not restricted to its owner\n";
        return false;
    }
    try {
        keysearcher::create_node_identity(path, identity);
        std::cerr << "shared node identity allowed replacement\n";
        return false;
    } catch (const std::runtime_error&) {
    }
    return true;
}

bool test_node_identity_symbolic_link_rejected()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path target = temporary.path() / "target";
    const std::filesystem::path link = temporary.path() / "node.identity";
    if (symlink(target.c_str(), link.c_str()) != 0) {
        throw std::runtime_error("cannot create node-identity test symbolic link");
    }
    try {
        static_cast<void>(keysearcher::load_node_identity(link));
        std::cerr << "shared node identity accepted a symbolic link\n";
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

bool test_symbolic_link_rejected()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path target = temporary.path() / "target";
    const std::filesystem::path link = temporary.path() / "worker.db";
    if (symlink(target.c_str(), link.c_str()) != 0) {
        throw std::runtime_error("cannot create worker-state test symbolic link");
    }
    try {
        const keysearcher::WorkerState state(link);
        std::cerr << "worker state accepted a symbolic link\n";
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

bool test_concurrent_state_umask_guard()
{
    const TemporaryDirectory temporary;
    const mode_t original_umask = umask(0022);
    const UmaskRestore restore(original_umask);
    const std::filesystem::path first_database = temporary.path() / "first.db";
    const std::filesystem::path second_database = temporary.path() / "second.db";
    const std::filesystem::path protected_probe = temporary.path() / "protected";
    const std::filesystem::path restored_probe = temporary.path() / "restored";

    {
        const keysearcher::WorkerState first(first_database);
        {
            const keysearcher::WorkerState second(second_database);
        }
        const int descriptor =
            open(protected_probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
        if (descriptor < 0 || close(descriptor) != 0) {
            throw std::runtime_error("cannot create protected umask probe");
        }
        struct stat metadata {};
        if (stat(protected_probe.c_str(), &metadata) != 0 ||
            (metadata.st_mode & 0777) != 0600) {
            std::cerr << "closing one executor restored the shared umask early\n";
            return false;
        }
    }

    const int descriptor =
        open(restored_probe.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (descriptor < 0 || close(descriptor) != 0) {
        throw std::runtime_error("cannot create restored umask probe");
    }
    struct stat metadata {};
    if (stat(restored_probe.c_str(), &metadata) != 0 ||
        (metadata.st_mode & 0777) != 0644) {
        std::cerr << "last executor did not restore the original umask\n";
        return false;
    }
    return true;
}

bool test_legacy_cpu_identity_migrated()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path database = temporary.path() / "legacy.db";
    sqlite3* handle = nullptr;
    if (sqlite3_open(database.c_str(), &handle) != SQLITE_OK) {
        throw std::runtime_error("cannot create legacy worker-state database");
    }
    const char* setup =
        "CREATE TABLE identity ("
        "singleton INTEGER PRIMARY KEY CHECK (singleton = 1),"
        "node_id TEXT NOT NULL, executor_id TEXT NOT NULL, credential TEXT NOT NULL);"
        "INSERT INTO identity VALUES(1, 'node', 'executor', 'credential');";
    char* message = nullptr;
    const int status = sqlite3_exec(handle, setup, nullptr, nullptr, &message);
    const std::string detail = message == nullptr ? "" : message;
    sqlite3_free(message);
    sqlite3_close(handle);
    if (status != SQLITE_OK) {
        throw std::runtime_error("cannot prepare legacy worker state: " + detail);
    }
    if (chmod(database.c_str(), S_IRUSR | S_IWUSR) != 0) {
        throw std::runtime_error("cannot protect legacy worker-state database");
    }

    const keysearcher::WorkerState state(database);
    const std::optional<keysearcher::WorkerIdentity> identity = state.identity();
    if (!identity || identity->backend_kind != "cpu") {
        std::cerr << "legacy worker identity was not migrated to the CPU backend\n";
        return false;
    }
    return true;
}

bool test_legacy_assignment_migrated()
{
    const TemporaryDirectory temporary;
    const std::filesystem::path database = temporary.path() / "legacy-assignment.db";
    sqlite3* handle = nullptr;
    if (sqlite3_open(database.c_str(), &handle) != SQLITE_OK) {
        throw std::runtime_error("cannot create legacy assignment database");
    }
    const char* setup =
        "CREATE TABLE assignment ("
        "singleton INTEGER PRIMARY KEY CHECK (singleton = 1),"
        "assignment_id TEXT NOT NULL, work_unit_id TEXT NOT NULL,"
        "first_group INTEGER NOT NULL, end_group INTEGER NOT NULL,"
        "candidate_count INTEGER NOT NULL, heartbeat_seconds INTEGER NOT NULL,"
        "target BLOB NOT NULL, groups_completed INTEGER NOT NULL DEFAULT 0,"
        "candidates_tested INTEGER NOT NULL DEFAULT 0,"
        "candidates_found INTEGER NOT NULL DEFAULT 0);"
        "INSERT INTO assignment VALUES(1,"
        "'00000000-0000-4000-8000-000000000001',"
        "'00000000-0000-4000-8000-000000000002',"
        "0,1,1,60,X'EEF6B057F92C7692',0,0,0);";
    char* message = nullptr;
    const int status = sqlite3_exec(handle, setup, nullptr, nullptr, &message);
    const std::string detail = message == nullptr ? "" : message;
    sqlite3_free(message);
    sqlite3_close(handle);
    if (status != SQLITE_OK) {
        throw std::runtime_error("cannot prepare legacy assignment: " + detail);
    }
    if (chmod(database.c_str(), S_IRUSR | S_IWUSR) != 0) {
        throw std::runtime_error("cannot protect legacy assignment database");
    }

    const keysearcher::WorkerState state(database);
    const std::optional<keysearcher::StoredAssignment> assignment =
        state.assignment();
    if (!assignment || !assignment->campaign_id.empty() ||
        assignment->campaign_version != 1U ||
        assignment->generator_version != 1U ||
        !assignment->lease_expires_at.empty()) {
        std::cerr << "legacy assignment metadata was not migrated conservatively\n";
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    try {
        if (!test_shared_node_identity() ||
            !test_node_identity_symbolic_link_rejected() ||
            !test_recovery_and_idempotency() ||
            !test_utf8_database_path() ||
            !test_assignment_evidence_recovery_and_ordering() ||
            !test_symbolic_link_rejected() ||
            !test_concurrent_state_umask_guard() ||
            !test_legacy_cpu_identity_migrated() ||
            !test_legacy_assignment_migrated()) {
            return EXIT_FAILURE;
        }
        std::cout << "keysearcher worker-state tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "worker-state test setup failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
