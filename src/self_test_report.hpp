/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Structured evidence emitted by the offline backend self-test. This type is
 * deliberately limited to result-compatibility metadata: local device IDs,
 * display names and other physical identity do not have a representation here.
 */
#ifndef KEYSEARCHER_SELF_TEST_REPORT_HPP
#define KEYSEARCHER_SELF_TEST_REPORT_HPP

#include <keysearcher/backend_self_test.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher {

struct OfflineSelfTestExecutorReport {
    std::string backend_kind;
    std::string backend_version;
    std::string configuration_fingerprint;
    std::optional<BackendSelfTestReport> smoke;
    std::optional<BackendSelfTestReport> randomized;
    std::optional<BackendConformanceTestReport> conformance;
    std::optional<std::string> error;
};

/* Serialize one complete offline run as a single JSON document. Successful
 * records contain smoke evidence and no error; failed records contain an error
 * and may omit metadata which could not be read before backend construction.
 * The serializer rejects internally inconsistent records rather than emitting
 * ambiguous qualification evidence. */
std::string serialize_self_test_report(
    std::string_view worker_version,
    const std::vector<OfflineSelfTestExecutorReport>& executors);

}  // namespace keysearcher

#endif
