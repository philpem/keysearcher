/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Client contract tests for worker API v1. The successful fixtures mirror the
 * authoritative OpenAPI response examples and remain separate from the parser
 * implementation. Mutated responses exercise the compatibility decisions that
 * protect canonical coverage: required work identity, exact integer syntax,
 * duplicate rejection and the supported generator version.
 */
#include "worker_protocol.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <variant>

namespace {

std::string read_fixture(const std::filesystem::path& path)
{
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("cannot open worker protocol fixture: " +
                                 path.string());
    }
    std::string result{std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>()};
    if (!result.empty() && result.back() == '\n') {
        result.pop_back();
    }
    return result;
}

bool expect_rejected(const std::string& response, const std::string& subject)
{
    try {
        static_cast<void>(keysearcher::worker_protocol::parse_work(response));
        std::cerr << "worker protocol accepted " << subject << '\n';
        return false;
    } catch (const std::runtime_error&) {
        return true;
    }
}

bool test_assignment(const std::string& response)
{
    const keysearcher::worker_protocol::Work work =
        keysearcher::worker_protocol::parse_work(response);
    if (!std::holds_alternative<keysearcher::StoredAssignment>(work)) {
        std::cerr << "assignment fixture decoded as a diagnostic\n";
        return false;
    }
    const keysearcher::StoredAssignment& assignment =
        std::get<keysearcher::StoredAssignment>(work);
    if (assignment.campaign_id !=
            "00000000-0000-4000-8000-000000000003" ||
        assignment.campaign_version != 7U || assignment.generator_version != 1U ||
        assignment.candidate_count != 1U ||
        assignment.lease_expires_at != "2026-12-14T12:34:56+00:00") {
        std::cerr << "assignment fixture lost versioned work identity\n";
        return false;
    }

    std::string unsupported = response;
    unsupported.replace(unsupported.find("\"generator_version\": 1"),
                        std::string("\"generator_version\": 1").size(),
                        "\"generator_version\": 2");
    std::string duplicated = response;
    duplicated.insert(duplicated.find("\"lease_expires_at\""),
                      "\"generator_version\": 1,\n    ");
    std::string malformed = response;
    malformed.replace(malformed.find("\"candidate_count\": 1"),
                      std::string("\"candidate_count\": 1").size(),
                      "\"candidate_count\": 1oops");
    std::string zero_heartbeat = response;
    zero_heartbeat.replace(
        zero_heartbeat.find("\"heartbeat_interval_seconds\": 60"),
        std::string("\"heartbeat_interval_seconds\": 60").size(),
        "\"heartbeat_interval_seconds\": 0");
    std::string excessive_heartbeat = response;
    excessive_heartbeat.replace(
        excessive_heartbeat.find("\"heartbeat_interval_seconds\": 60"),
        std::string("\"heartbeat_interval_seconds\": 60").size(),
        "\"heartbeat_interval_seconds\": 86401");
    const std::string nested = "{\"payload\":" + response + "}";
    const std::string trailing = response + " trailing";
    const std::string malformed_unknown =
        response.substr(0U, response.size() - 1U) +
        ",\"metadata\":[1,]}";
    std::string nested_metadata = response;
    nested_metadata.insert(
        nested_metadata.find('{') + 1U,
        "\"metadata\":{\"diagnostic_id\":\"nested-value\"},");
    if (!std::holds_alternative<keysearcher::StoredAssignment>(
            keysearcher::worker_protocol::parse_work(nested_metadata))) {
        std::cerr << "nested metadata changed the top-level response type\n";
        return false;
    }
    return expect_rejected(unsupported, "an unsupported generator version") &&
           expect_rejected(duplicated, "a duplicated generator version") &&
           expect_rejected(malformed, "a malformed candidate count") &&
           expect_rejected(zero_heartbeat, "a zero heartbeat interval") &&
           expect_rejected(excessive_heartbeat,
                           "an excessive heartbeat interval") &&
           expect_rejected(nested, "required fields nested below the response") &&
           expect_rejected(trailing, "trailing content after the response") &&
           expect_rejected(malformed_unknown,
                           "malformed JSON in an unknown property");
}

bool test_diagnostic(const std::string& response)
{
    const keysearcher::worker_protocol::Work work =
        keysearcher::worker_protocol::parse_work(response);
    if (!std::holds_alternative<keysearcher::worker_protocol::Diagnostic>(work)) {
        std::cerr << "diagnostic fixture decoded as an assignment\n";
        return false;
    }
    const auto& diagnostic =
        std::get<keysearcher::worker_protocol::Diagnostic>(work);
    if (diagnostic.diagnostic_id != "diagnostic-v2-positive" ||
        diagnostic.configuration_generation != 3U ||
        diagnostic.candidate_count != 1U) {
        std::cerr << "diagnostic fixture decoded incorrectly\n";
        return false;
    }

    /* Configuration generation zero is the initial state of every executor.
     * Positive generations represent later backend-fingerprint changes; both
     * are valid identities under the worker API contract. */
    std::string initial_generation = response;
    initial_generation.replace(
        initial_generation.find("\"configuration_generation\": 3"),
        std::string("\"configuration_generation\": 3").size(),
        "\"configuration_generation\": 0");
    const keysearcher::worker_protocol::Work initial_work =
        keysearcher::worker_protocol::parse_work(initial_generation);
    const auto& initial_diagnostic =
        std::get<keysearcher::worker_protocol::Diagnostic>(initial_work);
    if (initial_diagnostic.configuration_generation != 0U) {
        std::cerr << "initial diagnostic generation zero was not preserved\n";
        return false;
    }

    std::string negative_generation = response;
    negative_generation.replace(
        negative_generation.find("\"configuration_generation\": 3"),
        std::string("\"configuration_generation\": 3").size(),
        "\"configuration_generation\": -1");
    std::string overflowing_generation = response;
    overflowing_generation.replace(
        overflowing_generation.find("\"configuration_generation\": 3"),
        std::string("\"configuration_generation\": 3").size(),
        "\"configuration_generation\": 18446744073709551616");
    const std::string both_work_types =
        response.substr(0U, response.size() - 1U) +
        ",\"assignment\":{}}";
    std::string scalar_diagnostic = response;
    const std::size_t diagnostic_value =
        scalar_diagnostic.find('{', scalar_diagnostic.find("\"diagnostic\""));
    scalar_diagnostic.replace(
        diagnostic_value,
        scalar_diagnostic.size() - diagnostic_value - 1U, "null");
    return expect_rejected(negative_generation,
                           "a negative diagnostic generation") &&
           expect_rejected(overflowing_generation,
                           "an overflowing diagnostic generation") &&
           expect_rejected(both_work_types,
                           "both assignment and diagnostic work") &&
           expect_rejected(scalar_diagnostic,
                           "a non-object diagnostic envelope");
}

bool request_matches_fixture(const std::filesystem::path& fixture_directory,
                             const std::string& actual,
                             const std::filesystem::path& fixture)
{
    if (actual == read_fixture(fixture_directory / fixture)) {
        return true;
    }
    std::cerr << "serialized request differs from " << fixture << '\n';
    return false;
}

bool test_request_serialization(const std::filesystem::path& fixture_directory)
{
    const keysearcher::WorkerIdentity identity{
        "00000000-0000-4000-8000-000000000001",
        "00000000-0000-4000-8000-000000000002",
        "credential-value",
        "cuda",
    };
    const keysearcher::cmd05::Key zero_key{};

    return request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_node_registration(identity),
               "worker-v1-node-registration.json") &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_executor_registration(
                   "cuda", "0.8.0", "cuda-bitslice-v1", "cuda;class=8.9",
                   "NVIDIA GeForce RTX 3060"),
               "worker-v1-executor-registration.json") &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_benchmark(35730092U),
               "worker-v1-benchmark.json") &&
           keysearcher::worker_protocol::serialize_work_request(std::nullopt) ==
               "{}" &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_work_request(300U),
               "worker-v1-work-request.json") &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_diagnostic_result(
                   3U, zero_key),
               "worker-v1-diagnostic-result.json") &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_candidate(zero_key),
               "worker-v1-candidate.json") &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_completion(
                   keysearcher::worker_protocol::CompletionOutcome::candidate_reported,
                   456533U, 1234U),
               "worker-v1-completion.json") &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_heartbeat(17U),
               "worker-v1-heartbeat.json");
}

bool test_profile_path()
{
    const std::string node_id = "00000000-0000-4000-8000-000000000001";
    const std::string path =
        "/nodes/00000000-0000-4000-8000-000000000001/profile?token=secret";
    if (keysearcher::worker_protocol::parse_profile_path(
            "{\"profile_path\":\"" + path + "\"}", node_id) != path) {
        std::cerr << "profile path response decoded incorrectly\n";
        return false;
    }
    try {
        static_cast<void>(keysearcher::worker_protocol::parse_profile_path(
            "{\"profile_path\":\"https://attacker.invalid/profile?token=x\"}",
            node_id));
    } catch (const std::runtime_error&) {
        return true;
    }
    std::cerr << "worker protocol accepted a cross-origin profile URL\n";
    return false;
}

bool test_problem_code()
{
    const std::string response =
        R"({"code":"assignment_not_active","status":409,"title":"Assignment is not active"})";
    if (keysearcher::worker_protocol::parse_problem_code(response) !=
        "assignment_not_active") {
        std::cerr << "problem response decoded the wrong code\n";
        return false;
    }
    try {
        static_cast<void>(keysearcher::worker_protocol::parse_problem_code(
            R"({"status":409})"));
    } catch (const std::runtime_error&) {
        return true;
    }
    std::cerr << "worker protocol accepted a problem response without a code\n";
    return false;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        if (argc != 5) {
            throw std::runtime_error(
                "expected assignment, diagnostic, assignment-state and request fixtures");
        }
        if (!test_assignment(read_fixture(argv[1])) ||
            !test_diagnostic(read_fixture(argv[2])) ||
            keysearcher::worker_protocol::parse_assignment_state(
                read_fixture(argv[3]),
                "00000000-0000-4000-8000-000000000001") != "leased" ||
            !keysearcher::worker_protocol::parse_diagnostic_passed(
                "{\"passed\":true}") ||
            !test_problem_code() ||
            !test_profile_path() ||
            !test_request_serialization(argv[4])) {
            return EXIT_FAILURE;
        }
        std::cout << "keysearcher worker protocol tests passed\n";
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "worker protocol test failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
