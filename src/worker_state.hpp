/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Durable Linux worker state. SQLite transactions keep identity, the current
 * assignment checkpoint and pending idempotency keys recoverable across process
 * termination without exposing SQL details to the network or compute layers.
 */
#ifndef KEYSEARCHER_WORKER_STATE_HPP
#define KEYSEARCHER_WORKER_STATE_HPP

#include <keysearcher/cmd05.hpp>

#include <sys/types.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

struct sqlite3;

namespace keysearcher {

struct WorkerIdentity {
    std::string node_id;
    std::string executor_id;
    std::string credential;
    std::string backend_kind;
};

struct StoredAssignment {
    std::string assignment_id;
    std::string work_unit_id;
    std::uint64_t first_group;
    std::uint64_t end_group;
    std::uint64_t candidate_count;
    std::uint64_t heartbeat_interval_seconds;
    cmd05::Output target;
    std::uint64_t groups_completed = 0;
    std::uint64_t candidates_tested = 0;
    std::uint64_t candidates_found = 0;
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
                    std::uint64_t candidates_found);
    void clear_assignment();

    std::string idempotency_key(std::string_view operation,
                                std::string_view method,
                                std::string_view path,
                                std::string_view body,
                                std::string_view generated_key);
    void complete_operation(std::string_view operation);

private:
    void execute(std::string_view sql) const;

    sqlite3* database_ = nullptr;
    mode_t previous_umask_ = 0;
    bool umask_active_ = false;
};

}  // namespace keysearcher

#endif
