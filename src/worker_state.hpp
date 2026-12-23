/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Durable worker state. SQLite transactions keep identity, the current
 * assignment checkpoint, evidence and pending idempotent requests recoverable
 * across process termination without exposing SQL details to the network or
 * compute layers.
 */
#ifndef KEYSEARCHER_WORKER_STATE_HPP
#define KEYSEARCHER_WORKER_STATE_HPP

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct sqlite3;

namespace keysearcher {

class WorkerStateSecurity;

struct WorkerIdentity {
    std::string node_id;
    std::string executor_id;
    std::string credential;
    std::string backend_kind;
};

struct StoredAssignment {
    std::string assignment_id;
    std::string work_unit_id;
    std::string campaign_id;
    std::uint64_t campaign_version;
    std::uint64_t generator_version;
    std::string lease_expires_at;
    std::uint64_t first_group;
    std::uint64_t end_group;
    std::uint64_t candidate_count;
    std::uint64_t heartbeat_interval_seconds;
    cmd05::Output target;
    std::uint64_t groups_completed = 0;
    std::uint64_t candidates_tested = 0;
    std::uint64_t candidates_found = 0;
    // Active search time accumulated across process invocations. A missing
    // value identifies progress migrated from a release which did not retain
    // timing; that assignment cannot produce a valid throughput sample.
    std::optional<std::uint64_t> elapsed_ms = 0U;
};

// Exact durable HTTP request. Replaying this value preserves both request
// content and idempotency identity after an ambiguous transport failure.
struct PendingRequest {
    std::string operation;
    std::string idempotency_key;
    std::string method;
    std::string path;
    std::string body;
};

enum class AssignmentEvidenceKind {
    candidate = 0,
    heartbeat = 1,
    completion = 2,
};

struct PendingAssignmentEvidence {
    AssignmentEvidenceKind kind;
    PendingRequest request;
};

class WorkerState {
public:
    explicit WorkerState(const std::filesystem::path& path);
    ~WorkerState();

    WorkerState(const WorkerState&) = delete;
    WorkerState& operator=(const WorkerState&) = delete;

    std::optional<WorkerIdentity> identity() const;
    void store_identity(const WorkerIdentity& identity);

    std::optional<StoredAssignment> assignment() const;
    void store_assignment(const StoredAssignment& assignment);
    void checkpoint(std::uint64_t groups_completed,
                    std::uint64_t candidates_tested,
                    std::uint64_t candidates_found,
                    std::uint64_t elapsed_ms);
    void clear_assignment();

    bool persist_candidate(std::string_view assignment_id,
                           std::string_view candidate,
                           std::string_view path, std::string_view body,
                           std::string_view generated_key);
    void store_latest_heartbeat(std::string_view assignment_id,
                                std::string_view path, std::string_view body,
                                std::string_view generated_key);
    void store_completion(std::string_view assignment_id,
                          std::string_view path, std::string_view body,
                          std::string_view generated_key);
    std::vector<PendingAssignmentEvidence> pending_assignment_evidence(
        std::string_view assignment_id) const;
    void acknowledge_assignment_evidence(std::string_view operation);

    std::string idempotency_key(std::string_view operation,
                                std::string_view method,
                                std::string_view path,
                                std::string_view body,
                                std::string_view generated_key);
    std::vector<PendingRequest> pending_operations() const;
    // Remove a pending outbox operation, either because it was acknowledged
    // or because it belongs to an obsolete process session.
    void complete_operation(std::string_view operation);

private:
    void execute(std::string_view sql) const;

    std::unique_ptr<WorkerStateSecurity> security_;
    sqlite3* database_ = nullptr;
};

}  // namespace keysearcher

#endif
