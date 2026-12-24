/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Worker API v1 response decoding and compatibility checks. This module is the
 * client-side protocol boundary: it converts the authoritative JSON wire
 * representation into typed values before orchestration or durable state sees
 * it. The decoder accepts additional fields for forward-compatible v1 changes,
 * but rejects missing, duplicated, malformed or unsupported required fields.
 */
#ifndef KEYSEARCHER_WORKER_PROTOCOL_HPP
#define KEYSEARCHER_WORKER_PROTOCOL_HPP

#include "worker_state.hpp"

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>

namespace keysearcher::worker_protocol {

constexpr std::uint64_t kSupportedGeneratorVersion = 1U;
constexpr std::uint64_t kMinimumHeartbeatIntervalSeconds = 1U;
constexpr std::uint64_t kMaximumHeartbeatIntervalSeconds = 24U * 60U * 60U;

struct Diagnostic {
    std::string diagnostic_id;
    std::uint64_t configuration_generation;
    cmd05::Output target;
    std::uint64_t first_group;
    std::uint64_t end_group;
    std::uint64_t candidate_count;
};

enum class CompletionOutcome {
    not_found,
    candidate_reported,
    execution_error,
};

using Work = std::variant<StoredAssignment, Diagnostic>;

Work parse_work(std::string_view response);
std::string parse_assignment_state(std::string_view response,
                                   std::string_view expected_assignment_id);
/* Decode the stable machine-readable identifier from an RFC 9457-style
 * problem response. Callers use this only after checking the HTTP status. */
std::string parse_problem_code(std::string_view response);
bool parse_diagnostic_passed(std::string_view response);
std::string parse_profile_path(std::string_view response,
                               std::string_view expected_node_id);

std::string serialize_node_registration(const WorkerIdentity& identity);
std::string serialize_executor_registration(
    std::string_view backend_kind, std::string_view worker_version,
    std::string_view backend_version, std::string_view configuration_fingerprint,
    std::string_view hardware_model);
std::string serialize_benchmark(std::uint64_t candidates_per_second);
/* An absent limit preserves the original empty work request. A bounded request
 * tells the scheduler how much campaign time remains, allowing it to shorten
 * the next assignment without changing the worker's soft-drain semantics. */
std::string serialize_work_request(
    std::optional<std::uint64_t> maximum_assignment_seconds);
std::string serialize_diagnostic_result(
    std::uint64_t configuration_generation,
    const std::optional<cmd05::Key>& candidate);
std::string serialize_candidate(const cmd05::Key& candidate);
std::string serialize_completion(CompletionOutcome outcome,
                                 std::uint64_t candidates_tested,
                                 std::uint64_t elapsed_ms);
std::string serialize_heartbeat(std::uint64_t groups_completed);

}  // namespace keysearcher::worker_protocol

#endif
