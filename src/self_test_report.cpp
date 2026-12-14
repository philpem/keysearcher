/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * JSON serialization for privacy-bounded offline self-test evidence. Keeping
 * this separate from worker orchestration makes the schema independently
 * testable and prevents local executor identity leaking into release reports.
 */
#include "self_test_report.hpp"

#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace keysearcher {
namespace {

void append_json_string(std::ostringstream& output, std::string_view value)
{
    output << '"';
    for (const char character : value) {
        const unsigned char byte = static_cast<unsigned char>(character);
        switch (byte) {
        case '"':
            output << "\\\"";
            break;
        case '\\':
            output << "\\\\";
            break;
        case '\b':
            output << "\\b";
            break;
        case '\f':
            output << "\\f";
            break;
        case '\n':
            output << "\\n";
            break;
        case '\r':
            output << "\\r";
            break;
        case '\t':
            output << "\\t";
            break;
        default:
            if (byte < 0x20U) {
                output << "\\u" << std::hex << std::setw(4)
                       << std::setfill('0') << static_cast<unsigned>(byte)
                       << std::dec;
            } else {
                output << static_cast<char>(byte);
            }
        }
    }
    output << '"';
}

void append_vector(std::ostringstream& output,
                   const BackendSelfTestVectorReport& vector)
{
    output << "{\"candidates_tested\":" << vector.candidates_tested
           << ",\"candidates_found\":" << vector.candidates_found << '}';
}

void append_test(std::ostringstream& output,
                 const BackendSelfTestReport& report)
{
    output << "{\"positive\":";
    append_vector(output, report.positive);
    output << ",\"negative\":";
    append_vector(output, report.negative);
    output << '}';
}

void validate_record(const OfflineSelfTestExecutorReport& executor)
{
    const bool passed = executor.smoke.has_value() ||
                        executor.conformance.has_value();
    const bool failed = executor.error.has_value();
    if (passed == failed) {
        throw std::invalid_argument(
            "self-test report record must contain either smoke evidence or an error");
    }
    if (executor.randomized && !executor.smoke) {
        throw std::invalid_argument(
            "randomized self-test evidence requires startup smoke evidence");
    }
    if (executor.smoke && executor.conformance) {
        throw std::invalid_argument(
            "self-test report record cannot mix startup and conformance evidence");
    }
}

}  // namespace

std::string serialize_self_test_report(
    std::string_view worker_version,
    const std::vector<OfflineSelfTestExecutorReport>& executors)
{
    std::ostringstream output;
    output << "{\"schema_version\":1,\"worker_version\":";
    append_json_string(output, worker_version);
    output << ",\"executors\":[";
    for (std::size_t index = 0U; index < executors.size(); ++index) {
        const OfflineSelfTestExecutorReport& executor = executors[index];
        validate_record(executor);
        const bool passed = executor.smoke.has_value() ||
                            executor.conformance.has_value();
        if (index != 0U) {
            output << ',';
        }
        output << "{\"backend_kind\":";
        append_json_string(output, executor.backend_kind);
        output << ",\"backend_version\":";
        append_json_string(output, executor.backend_version);
        output << ",\"configuration_fingerprint\":";
        append_json_string(output, executor.configuration_fingerprint);
        output << ",\"status\":\"" << (passed ? "pass" : "fail")
               << "\",\"smoke\":";
        if (executor.smoke) {
            append_test(output, *executor.smoke);
        } else {
            output << "null";
        }
        output << ",\"randomized\":";
        if (executor.randomized) {
            append_test(output, *executor.randomized);
        } else {
            output << "null";
        }
        output << ",\"conformance\":";
        if (executor.conformance) {
            output << "{\"smoke\":";
            append_test(output, executor.conformance->smoke);
            output << ",\"maximum_fibre\":";
            append_test(output, executor.conformance->maximum_fibre);
            output << '}';
        } else {
            output << "null";
        }
        output << ",\"error\":";
        if (executor.error) {
            append_json_string(output, *executor.error);
        } else {
            output << "null";
        }
        output << '}';
    }
    output << "]}";
    return output.str();
}

}  // namespace keysearcher
