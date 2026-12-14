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
    return expect_rejected(unsupported, "an unsupported generator version") &&
           expect_rejected(duplicated, "a duplicated generator version") &&
           expect_rejected(malformed, "a malformed candidate count");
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
    return expect_rejected(negative_generation,
                           "a negative diagnostic generation") &&
           expect_rejected(overflowing_generation,
                           "an overflowing diagnostic generation");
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
                   "cuda", "0.8.0", "cuda-bitslice-v1", "cuda;class=8.9"),
               "worker-v1-executor-registration.json") &&
           request_matches_fixture(
               fixture_directory,
               keysearcher::worker_protocol::serialize_benchmark(35730092U),
               "worker-v1-benchmark.json") &&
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
