/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * SQLite implementation of durable worker state. Assignment evidence is kept
 * until terminal acknowledgement; candidates are immutable, heartbeats are
 * replaceable, and completion requests are replayed exactly. Every SQL
 * statement is fixed and untrusted values are bound parameters. The state
 * database is a regular mode-0600 file and symbolic links are rejected.
 */
#include "worker_state.hpp"

#include "worker_state_security.hpp"

#include <sqlite3.h>

#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace keysearcher {
namespace {

class Statement {
public:
    Statement(sqlite3* database, const char* sql) : database_(database)
    {
        const int status = sqlite3_prepare_v2(database, sql, -1, &statement_, nullptr);
        if (status != SQLITE_OK) {
            throw std::runtime_error(std::string("cannot prepare worker-state SQL: ") +
                                     sqlite3_errmsg(database));
        }
    }

    ~Statement()
    {
        sqlite3_finalize(statement_);
    }

    sqlite3_stmt* get() const
    {
        return statement_;
    }

    void expect_done()
    {
        if (sqlite3_step(statement_) != SQLITE_DONE) {
            throw std::runtime_error(std::string("worker-state SQL failed: ") +
                                     sqlite3_errmsg(database_));
        }
    }

    Statement(const Statement&) = delete;
    Statement& operator=(const Statement&) = delete;

private:
    sqlite3* database_;
    sqlite3_stmt* statement_ = nullptr;
};

void bind_text(sqlite3_stmt* statement, int index, std::string_view value)
{
    if (value.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::length_error("worker-state text value is too large");
    }
    if (sqlite3_bind_text(statement, index, value.data(),
                          static_cast<int>(value.size()), SQLITE_TRANSIENT) !=
        SQLITE_OK) {
        throw std::runtime_error("cannot bind worker-state text value");
    }
}

void bind_u64(sqlite3_stmt* statement, int index, std::uint64_t value)
{
    if (value > static_cast<std::uint64_t>(std::numeric_limits<sqlite3_int64>::max())) {
        throw std::overflow_error("worker-state integer exceeds SQLite range");
    }
    if (sqlite3_bind_int64(statement, index, static_cast<sqlite3_int64>(value)) !=
        SQLITE_OK) {
        throw std::runtime_error("cannot bind worker-state integer value");
    }
}

std::string column_text(sqlite3_stmt* statement, int column)
{
    const auto* value = sqlite3_column_text(statement, column);
    if (value == nullptr) {
        throw std::runtime_error("worker-state text column is unexpectedly null");
    }
    return reinterpret_cast<const char*>(value);
}

std::uint64_t column_u64(sqlite3_stmt* statement, int column)
{
    const sqlite3_int64 value = sqlite3_column_int64(statement, column);
    if (value < 0) {
        throw std::runtime_error("worker-state integer column is negative");
    }
    return static_cast<std::uint64_t>(value);
}

std::optional<std::uint64_t> column_optional_u64(
    sqlite3_stmt* statement, int column)
{
    if (sqlite3_column_type(statement, column) == SQLITE_NULL) {
        return std::nullopt;
    }
    return column_u64(statement, column);
}

bool table_has_column(sqlite3* database, const char* table, const char* column)
{
    const std::string sql = "PRAGMA table_info(" + std::string(table) + ")";
    Statement query(database, sql.c_str());
    int status = SQLITE_OK;
    while ((status = sqlite3_step(query.get())) == SQLITE_ROW) {
        if (column_text(query.get(), 1) == column) {
            return true;
        }
    }
    if (status != SQLITE_DONE) {
        throw std::runtime_error(std::string("cannot inspect worker-state schema: ") +
                                 sqlite3_errmsg(database));
    }
    return false;
}

void rollback_noexcept(sqlite3* database) noexcept
{
    // Preserve the exception that caused the transaction to fail. A rollback
    // error is not actionable here and the database will be closed if unwinding
    // leaves the owning WorkerState scope.
    sqlite3_exec(database, "ROLLBACK", nullptr, nullptr, nullptr);
}

std::string sqlite_filename_utf8(const std::filesystem::path& path)
{
    // SQLite's narrow filename API requires UTF-8. C++20 changed u8string()
    // from std::string to std::u8string, but its code-unit object bytes remain
    // the UTF-8 byte sequence that SQLite expects.
    const auto utf8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(utf8.data()), utf8.size());
}

}  // namespace

WorkerState::WorkerState(const std::filesystem::path& path)
{
    security_ = std::make_unique<WorkerStateSecurity>(path);
    const std::string database_path = sqlite_filename_utf8(path);
    const int status = sqlite3_open_v2(
        database_path.c_str(), &database_,
        SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, nullptr);
    if (status != SQLITE_OK) {
        const std::string detail =
            database_ == nullptr ? "unknown SQLite error" : sqlite3_errmsg(database_);
        if (database_ != nullptr) {
            sqlite3_close(database_);
            database_ = nullptr;
        }
        throw std::runtime_error("cannot open worker state " + path.string() + ": " +
                                 detail);
    }
    try {
        security_->protect_opened_file(path);
        sqlite3_busy_timeout(database_, 5000);
        execute("PRAGMA foreign_keys = ON");
        execute("PRAGMA journal_mode = WAL");
        execute(
            "CREATE TABLE IF NOT EXISTS identity ("
            "singleton INTEGER PRIMARY KEY CHECK (singleton = 1),"
            "node_id TEXT NOT NULL, executor_id TEXT NOT NULL, credential TEXT NOT NULL,"
            "backend_kind TEXT NOT NULL)"
        );
        if (!table_has_column(database_, "identity", "backend_kind")) {
            // Milestone-2 databases predate heterogeneous executors. Every
            // released worker at that point was a CPU worker, so the migration
            // has one unambiguous value and preserves its executor identity.
            execute("ALTER TABLE identity ADD COLUMN backend_kind TEXT NOT NULL "
                    "DEFAULT 'cpu'");
        }
        execute(
            "CREATE TABLE IF NOT EXISTS assignment ("
            "singleton INTEGER PRIMARY KEY CHECK (singleton = 1),"
            "assignment_id TEXT NOT NULL, work_unit_id TEXT NOT NULL,"
            "campaign_id TEXT NOT NULL, campaign_version INTEGER NOT NULL,"
            "generator_version INTEGER NOT NULL, lease_expires_at TEXT NOT NULL,"
            "first_group INTEGER NOT NULL, end_group INTEGER NOT NULL,"
            "candidate_count INTEGER NOT NULL, heartbeat_seconds INTEGER NOT NULL,"
            "target BLOB NOT NULL, groups_completed INTEGER NOT NULL DEFAULT 0,"
            "candidates_tested INTEGER NOT NULL DEFAULT 0,"
            "candidates_found INTEGER NOT NULL DEFAULT 0,"
            "elapsed_ms INTEGER NOT NULL DEFAULT 0)"
        );
        if (!table_has_column(database_, "assignment", "campaign_id") ||
            !table_has_column(database_, "assignment", "campaign_version") ||
            !table_has_column(database_, "assignment", "generator_version") ||
            !table_has_column(database_, "assignment", "lease_expires_at")) {
            /* Pre-contract beta databases contain only generator-v1 work. Keep
             * an interrupted assignment resumable, while marking campaign
             * metadata unavailable rather than inventing an identifier. */
            execute("BEGIN IMMEDIATE");
            try {
                if (!table_has_column(database_, "assignment", "campaign_id")) {
                    execute("ALTER TABLE assignment ADD COLUMN campaign_id TEXT "
                            "NOT NULL DEFAULT ''");
                }
                if (!table_has_column(database_, "assignment",
                                      "campaign_version")) {
                    execute("ALTER TABLE assignment ADD COLUMN campaign_version "
                            "INTEGER NOT NULL DEFAULT 1");
                }
                if (!table_has_column(database_, "assignment",
                                      "generator_version")) {
                    execute("ALTER TABLE assignment ADD COLUMN generator_version "
                            "INTEGER NOT NULL DEFAULT 1");
                }
                if (!table_has_column(database_, "assignment",
                                      "lease_expires_at")) {
                    execute("ALTER TABLE assignment ADD COLUMN lease_expires_at "
                            "TEXT NOT NULL DEFAULT ''");
                }
                execute("COMMIT");
            } catch (...) {
                rollback_noexcept(database_);
                throw;
            }
        }
        if (!table_has_column(database_, "assignment", "elapsed_ms")) {
            // Retain NULL for an in-progress legacy assignment: its prior
            // active time is unknowable and must not become a rate sample.
            // Assignments created by this release always store a value.
            execute("ALTER TABLE assignment ADD COLUMN elapsed_ms INTEGER");
        }
        execute(
            "CREATE TABLE IF NOT EXISTS outbox ("
            "operation TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL,"
            "method TEXT NOT NULL, path TEXT NOT NULL, body TEXT NOT NULL)"
        );
        execute(
            "CREATE TABLE IF NOT EXISTS assignment_evidence ("
            "operation TEXT PRIMARY KEY, assignment_id TEXT NOT NULL,"
            "kind INTEGER NOT NULL CHECK(kind BETWEEN 0 AND 2),"
            "evidence_key TEXT NOT NULL, idempotency_key TEXT NOT NULL,"
            "method TEXT NOT NULL, path TEXT NOT NULL, body TEXT NOT NULL,"
            "acknowledged INTEGER NOT NULL DEFAULT 0 CHECK(acknowledged IN (0,1)),"
            "UNIQUE(assignment_id, kind, evidence_key))"
        );
    } catch (...) {
        sqlite3_close(database_);
        database_ = nullptr;
        throw;
    }
}

WorkerState::~WorkerState()
{
    if (database_ != nullptr) {
        sqlite3_close(database_);
    }
}

void WorkerState::execute(std::string_view sql) const
{
    char* message = nullptr;
    const std::string terminated(sql);
    const int status = sqlite3_exec(database_, terminated.c_str(), nullptr, nullptr,
                                    &message);
    if (status != SQLITE_OK) {
        const std::string detail = message == nullptr ? "unknown SQLite error" : message;
        sqlite3_free(message);
        throw std::runtime_error("worker-state SQL failed: " + detail);
    }
}

std::optional<WorkerIdentity> WorkerState::identity() const
{
    Statement query(database_,
                    "SELECT node_id, executor_id, credential, backend_kind "
                    "FROM identity "
                    "WHERE singleton = 1");
    const int status = sqlite3_step(query.get());
    if (status == SQLITE_DONE) {
        return std::nullopt;
    }
    if (status != SQLITE_ROW) {
        throw std::runtime_error(std::string("cannot read worker identity: ") +
                                 sqlite3_errmsg(database_));
    }
    return WorkerIdentity{
        column_text(query.get(), 0),
        column_text(query.get(), 1),
        column_text(query.get(), 2),
        column_text(query.get(), 3),
    };
}

void WorkerState::store_identity(const WorkerIdentity& identity)
{
    Statement insert(database_,
                     "INSERT INTO identity(singleton, node_id, executor_id, credential, "
                     "backend_kind) VALUES(1, ?, ?, ?, ?)");
    bind_text(insert.get(), 1, identity.node_id);
    bind_text(insert.get(), 2, identity.executor_id);
    bind_text(insert.get(), 3, identity.credential);
    bind_text(insert.get(), 4, identity.backend_kind);
    insert.expect_done();
}

std::optional<StoredAssignment> WorkerState::assignment() const
{
    Statement query(
        database_,
        "SELECT assignment_id, work_unit_id, campaign_id, campaign_version, "
        "generator_version, lease_expires_at, first_group, end_group, "
        "candidate_count, heartbeat_seconds, target, groups_completed, "
        "candidates_tested, candidates_found, elapsed_ms "
        "FROM assignment WHERE singleton = 1");
    const int status = sqlite3_step(query.get());
    if (status == SQLITE_DONE) {
        return std::nullopt;
    }
    if (status != SQLITE_ROW) {
        throw std::runtime_error(std::string("cannot read worker assignment: ") +
                                 sqlite3_errmsg(database_));
    }
    const void* target = sqlite3_column_blob(query.get(), 10);
    if (target == nullptr || sqlite3_column_bytes(query.get(), 10) != 8) {
        throw std::runtime_error("stored worker assignment has an invalid target");
    }
    StoredAssignment result{
        column_text(query.get(), 0),
        column_text(query.get(), 1),
        column_text(query.get(), 2),
        column_u64(query.get(), 3),
        column_u64(query.get(), 4),
        column_text(query.get(), 5),
        column_u64(query.get(), 6),
        column_u64(query.get(), 7),
        column_u64(query.get(), 8),
        column_u64(query.get(), 9),
        {},
        column_u64(query.get(), 11),
        column_u64(query.get(), 12),
        column_u64(query.get(), 13),
        column_optional_u64(query.get(), 14),
    };
    std::memcpy(result.target.data(), target, result.target.size());
    return result;
}

void WorkerState::store_assignment(const StoredAssignment& assignment)
{
    execute("BEGIN IMMEDIATE");
    try {
        execute("DELETE FROM assignment");
        Statement insert(
            database_,
            "INSERT INTO assignment(singleton, assignment_id, work_unit_id, "
            "campaign_id, campaign_version, generator_version, lease_expires_at, "
            "first_group, end_group, candidate_count, heartbeat_seconds, target, "
            "elapsed_ms) VALUES(1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)");
        bind_text(insert.get(), 1, assignment.assignment_id);
        bind_text(insert.get(), 2, assignment.work_unit_id);
        bind_text(insert.get(), 3, assignment.campaign_id);
        bind_u64(insert.get(), 4, assignment.campaign_version);
        bind_u64(insert.get(), 5, assignment.generator_version);
        bind_text(insert.get(), 6, assignment.lease_expires_at);
        bind_u64(insert.get(), 7, assignment.first_group);
        bind_u64(insert.get(), 8, assignment.end_group);
        bind_u64(insert.get(), 9, assignment.candidate_count);
        bind_u64(insert.get(), 10, assignment.heartbeat_interval_seconds);
        if (sqlite3_bind_blob(insert.get(), 11, assignment.target.data(),
                              static_cast<int>(assignment.target.size()),
                              SQLITE_TRANSIENT) != SQLITE_OK) {
            throw std::runtime_error("cannot bind worker assignment target");
        }
        if (!assignment.elapsed_ms) {
            throw std::runtime_error(
                "cannot store a new assignment without timing state");
        }
        bind_u64(insert.get(), 12, *assignment.elapsed_ms);
        insert.expect_done();
        execute("COMMIT");
    } catch (...) {
        rollback_noexcept(database_);
        throw;
    }
}

void WorkerState::checkpoint(std::uint64_t groups_completed,
                             std::uint64_t candidates_tested,
                             std::uint64_t candidates_found,
                             std::uint64_t elapsed_ms)
{
    Statement update(database_,
                     "UPDATE assignment SET groups_completed = ?, "
                     "candidates_tested = ?, candidates_found = ?, elapsed_ms = ? "
                     "WHERE singleton = 1");
    bind_u64(update.get(), 1, groups_completed);
    bind_u64(update.get(), 2, candidates_tested);
    bind_u64(update.get(), 3, candidates_found);
    bind_u64(update.get(), 4, elapsed_ms);
    update.expect_done();
    if (sqlite3_changes(database_) != 1) {
        throw std::runtime_error("cannot checkpoint absent worker assignment");
    }
}

void WorkerState::clear_assignment()
{
    execute("BEGIN IMMEDIATE");
    try {
        execute("DELETE FROM assignment_evidence WHERE assignment_id = "
                "(SELECT assignment_id FROM assignment WHERE singleton = 1)");
        execute("DELETE FROM assignment");
        execute("COMMIT");
    } catch (...) {
        rollback_noexcept(database_);
        throw;
    }
}

bool WorkerState::persist_candidate(
    std::string_view assignment_id, std::string_view candidate,
    std::string_view path, std::string_view body, std::string_view generated_key)
{
    const std::string operation = "candidate:" + std::string(assignment_id) + ":" +
                                  std::string(candidate);
    execute("BEGIN IMMEDIATE");
    try {
        Statement insert(
            database_,
            "INSERT OR IGNORE INTO assignment_evidence("
            "operation, assignment_id, kind, evidence_key, idempotency_key, method, "
            "path, body) VALUES(?, ?, 0, ?, ?, 'POST', ?, ?)");
        bind_text(insert.get(), 1, operation);
        bind_text(insert.get(), 2, assignment_id);
        bind_text(insert.get(), 3, candidate);
        bind_text(insert.get(), 4, generated_key);
        bind_text(insert.get(), 5, path);
        bind_text(insert.get(), 6, body);
        insert.expect_done();
        const bool inserted = sqlite3_changes(database_) == 1;
        if (inserted) {
            Statement update(database_,
                             "UPDATE assignment SET candidates_found = "
                             "candidates_found + 1 WHERE singleton = 1 AND "
                             "assignment_id = ?");
            bind_text(update.get(), 1, assignment_id);
            update.expect_done();
            if (sqlite3_changes(database_) != 1) {
                throw std::runtime_error(
                    "cannot attach candidate to absent worker assignment");
            }
        } else {
            Statement verify(database_,
                             "SELECT path, body FROM assignment_evidence "
                             "WHERE operation = ? AND assignment_id = ?");
            bind_text(verify.get(), 1, operation);
            bind_text(verify.get(), 2, assignment_id);
            if (sqlite3_step(verify.get()) != SQLITE_ROW ||
                column_text(verify.get(), 0) != path ||
                column_text(verify.get(), 1) != body) {
                throw std::runtime_error(
                    "stored candidate conflicts with rediscovered candidate content");
            }
        }
        execute("COMMIT");
        return inserted;
    } catch (...) {
        rollback_noexcept(database_);
        throw;
    }
}

void WorkerState::store_latest_heartbeat(
    std::string_view assignment_id, std::string_view path, std::string_view body,
    std::string_view generated_key)
{
    const std::string operation = "heartbeat:" + std::string(assignment_id);
    Statement replace(
        database_,
        "INSERT INTO assignment_evidence(operation, assignment_id, kind, "
        "evidence_key, idempotency_key, method, path, body, acknowledged) "
        "VALUES(?, ?, 1, 'latest', ?, 'POST', ?, ?, 0) "
        "ON CONFLICT(assignment_id, kind, evidence_key) DO UPDATE SET "
        "idempotency_key=excluded.idempotency_key, path=excluded.path, "
        "body=excluded.body, acknowledged=0");
    bind_text(replace.get(), 1, operation);
    bind_text(replace.get(), 2, assignment_id);
    bind_text(replace.get(), 3, generated_key);
    bind_text(replace.get(), 4, path);
    bind_text(replace.get(), 5, body);
    replace.expect_done();
}

void WorkerState::store_completion(
    std::string_view assignment_id, std::string_view path, std::string_view body,
    std::string_view generated_key)
{
    const std::string operation = "completion:" + std::string(assignment_id);
    Statement insert(
        database_,
        "INSERT OR IGNORE INTO assignment_evidence(operation, assignment_id, kind, "
        "evidence_key, idempotency_key, method, path, body) "
        "VALUES(?, ?, 2, 'completion', ?, 'POST', ?, ?)");
    bind_text(insert.get(), 1, operation);
    bind_text(insert.get(), 2, assignment_id);
    bind_text(insert.get(), 3, generated_key);
    bind_text(insert.get(), 4, path);
    bind_text(insert.get(), 5, body);
    insert.expect_done();

    // A completion is immutable. If one already exists, a caller must replay
    // that exact request rather than silently substituting new elapsed data.
    Statement verify(database_,
                     "SELECT path, body FROM assignment_evidence "
                     "WHERE operation = ?");
    bind_text(verify.get(), 1, operation);
    if (sqlite3_step(verify.get()) != SQLITE_ROW ||
        column_text(verify.get(), 0) != path || column_text(verify.get(), 1) != body) {
        throw std::runtime_error(
            "stored assignment completion conflicts with new completion content");
    }
}

std::vector<PendingAssignmentEvidence> WorkerState::pending_assignment_evidence(
    std::string_view assignment_id) const
{
    Statement query(
        database_,
        "SELECT kind, operation, idempotency_key, method, path, body "
        "FROM assignment_evidence WHERE assignment_id = ? AND acknowledged = 0 "
        "ORDER BY kind, operation");
    bind_text(query.get(), 1, assignment_id);
    std::vector<PendingAssignmentEvidence> requests;
    int status = SQLITE_OK;
    while ((status = sqlite3_step(query.get())) == SQLITE_ROW) {
        const std::uint64_t raw_kind = column_u64(query.get(), 0);
        if (raw_kind > 2U) {
            throw std::runtime_error("assignment evidence has an invalid kind");
        }
        requests.push_back(PendingAssignmentEvidence{
            static_cast<AssignmentEvidenceKind>(raw_kind),
            PendingRequest{column_text(query.get(), 1), column_text(query.get(), 2),
                           column_text(query.get(), 3), column_text(query.get(), 4),
                           column_text(query.get(), 5)}});
    }
    if (status != SQLITE_DONE) {
        throw std::runtime_error(std::string("cannot read assignment evidence: ") +
                                 sqlite3_errmsg(database_));
    }
    return requests;
}

void WorkerState::acknowledge_assignment_evidence(std::string_view operation)
{
    Statement update(database_,
                     "UPDATE assignment_evidence SET acknowledged = 1 "
                     "WHERE operation = ?");
    bind_text(update.get(), 1, operation);
    update.expect_done();
    if (sqlite3_changes(database_) != 1) {
        throw std::runtime_error("cannot acknowledge absent assignment evidence");
    }
}

std::string WorkerState::idempotency_key(
    std::string_view operation, std::string_view method, std::string_view path,
    std::string_view body, std::string_view generated_key)
{
    Statement query(database_,
                    "SELECT idempotency_key, method, path, body FROM outbox "
                    "WHERE operation = ?");
    bind_text(query.get(), 1, operation);
    const int status = sqlite3_step(query.get());
    if (status == SQLITE_ROW) {
        if (column_text(query.get(), 1) != method ||
            column_text(query.get(), 2) != path || column_text(query.get(), 3) != body) {
            throw std::runtime_error(
                "pending idempotent operation was reused with different content: " +
                std::string(operation));
        }
        return column_text(query.get(), 0);
    }
    if (status != SQLITE_DONE) {
        throw std::runtime_error(std::string("cannot read worker outbox: ") +
                                 sqlite3_errmsg(database_));
    }

    Statement insert(
        database_,
        "INSERT INTO outbox(operation, idempotency_key, method, path, body) "
        "VALUES(?, ?, ?, ?, ?)");
    bind_text(insert.get(), 1, operation);
    bind_text(insert.get(), 2, generated_key);
    bind_text(insert.get(), 3, method);
    bind_text(insert.get(), 4, path);
    bind_text(insert.get(), 5, body);
    insert.expect_done();
    return std::string(generated_key);
}

std::vector<PendingRequest> WorkerState::pending_operations() const
{
    Statement query(database_,
                    "SELECT operation, idempotency_key, method, path, body "
                    "FROM outbox ORDER BY operation");
    std::vector<PendingRequest> requests;
    int status = SQLITE_OK;
    while ((status = sqlite3_step(query.get())) == SQLITE_ROW) {
        requests.push_back(PendingRequest{column_text(query.get(), 0),
                                          column_text(query.get(), 1),
                                          column_text(query.get(), 2),
                                          column_text(query.get(), 3),
                                          column_text(query.get(), 4)});
    }
    if (status != SQLITE_DONE) {
        throw std::runtime_error(std::string("cannot enumerate worker outbox: ") +
                                 sqlite3_errmsg(database_));
    }
    return requests;
}

void WorkerState::complete_operation(std::string_view operation)
{
    Statement remove(database_, "DELETE FROM outbox WHERE operation = ?");
    bind_text(remove.get(), 1, operation);
    remove.expect_done();
}

}  // namespace keysearcher
