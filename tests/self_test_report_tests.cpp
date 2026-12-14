/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Schema and privacy-boundary tests for offline self-test JSON. Exact output is
 * intentional: the release qualification runner consumes this stable schema.
 */
#include "self_test_report.hpp"

#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool test_success_schema()
{
    const keysearcher::BackendSelfTestReport smoke{{1U, 1U}, {1U, 0U}};
    const keysearcher::BackendSelfTestReport randomized{{42U, 1U}, {1U, 0U}};
    const std::vector<keysearcher::OfflineSelfTestExecutorReport> reports{{
        "cuda", "cuda-v1", "class-1", smoke, randomized, std::nullopt,
        std::nullopt}};
    const std::string actual =
        keysearcher::serialize_self_test_report("0.8.0", reports);
    const std::string expected =
        "{\"schema_version\":1,\"worker_version\":\"0.8.0\","
        "\"executors\":[{\"backend_kind\":\"cuda\","
        "\"backend_version\":\"cuda-v1\","
        "\"configuration_fingerprint\":\"class-1\",\"status\":\"pass\","
        "\"smoke\":{\"positive\":{\"candidates_tested\":1,"
        "\"candidates_found\":1},\"negative\":{\"candidates_tested\":1,"
        "\"candidates_found\":0}},\"randomized\":{\"positive\":{"
        "\"candidates_tested\":42,\"candidates_found\":1},\"negative\":{"
        "\"candidates_tested\":1,\"candidates_found\":0}},"
        "\"conformance\":null,\"error\":null}]}";
    if (actual != expected) {
        std::cerr << "self-test JSON schema mismatch\nexpected: " << expected
                  << "\nactual:   " << actual << '\n';
        return false;
    }
    return true;
}

bool test_failure_escaping()
{
    const std::vector<keysearcher::OfflineSelfTestExecutorReport> reports{{
        "gpu", "unavailable", "unavailable", std::nullopt, std::nullopt,
        std::nullopt, "runtime \"failed\"\n"}};
    const std::string actual =
        keysearcher::serialize_self_test_report("test", reports);
    if (actual.find("\"status\":\"fail\"") == std::string::npos ||
        actual.find("runtime \\\"failed\\\"\\n") == std::string::npos) {
        std::cerr << "failure record was not escaped correctly: " << actual
                  << '\n';
        return false;
    }
    return true;
}

bool test_conformance_schema()
{
    const keysearcher::BackendSelfTestReport smoke{{1U, 1U}, {1U, 0U}};
    const keysearcher::BackendSelfTestReport maximum{
        {UINT64_C(16777216), 1U}, {1U, 0U}};
    const keysearcher::BackendConformanceTestReport conformance{smoke, maximum};
    const std::vector<keysearcher::OfflineSelfTestExecutorReport> reports{{
        "cpu", "cpu-v1", "class", std::nullopt, std::nullopt, conformance,
        std::nullopt}};
    const std::string actual =
        keysearcher::serialize_self_test_report("test", reports);
    if (actual.find("\"status\":\"pass\"") == std::string::npos ||
        actual.find("\"conformance\":{\"smoke\":") == std::string::npos ||
        actual.find("\"candidates_tested\":16777216") == std::string::npos) {
        std::cerr << "conformance evidence was not serialized correctly: "
                  << actual << '\n';
        return false;
    }
    return true;
}

bool test_inconsistent_record_rejected()
{
    const std::vector<keysearcher::OfflineSelfTestExecutorReport> reports{{
        "cpu", "cpu-v1", "class", std::nullopt, std::nullopt, std::nullopt,
        std::nullopt}};
    try {
        static_cast<void>(
            keysearcher::serialize_self_test_report("test", reports));
    } catch (const std::invalid_argument&) {
        return true;
    }
    std::cerr << "inconsistent self-test evidence was accepted\n";
    return false;
}

}  // namespace

int main()
{
    if (!test_success_schema() || !test_failure_escaping() ||
        !test_conformance_schema() ||
        !test_inconsistent_record_rejected()) {
        return 1;
    }
    std::cout << "self-test report tests passed\n";
    return 0;
}
