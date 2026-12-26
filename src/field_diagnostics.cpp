/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Deterministic JSON serialization for offline field diagnostics. This module
 * is intentionally unaware of command lines, environment variables, campaign
 * state and device stable IDs, so those values cannot be added accidentally by
 * broad system introspection.
 */
#include "field_diagnostics.hpp"

#include "gpu/fibre_work.hpp"

#include <cctype>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace keysearcher {
namespace {

constexpr std::size_t kMaximumTextBytes = 256U;
constexpr std::size_t kMaximumDiagnosticEntries = 32U;
constexpr std::size_t kMaximumBundleBytes = 64U * 1024U;

bool is_hex(char character)
{
    return std::isxdigit(static_cast<unsigned char>(character)) != 0;
}

bool starts_uuid(std::string_view value, std::size_t offset)
{
    constexpr std::size_t kUuidLength = 36U;
    if (value.size() - offset < kUuidLength) {
        return false;
    }
    for (std::size_t index = 0U; index < kUuidLength; ++index) {
        const bool separator =
            index == 8U || index == 13U || index == 18U || index == 23U;
        if ((separator && value[offset + index] != '-') ||
            (!separator && !is_hex(value[offset + index]))) {
            return false;
        }
    }
    return true;
}

bool starts_absolute_path(std::string_view value, std::size_t offset)
{
    if (value[offset] == '/') {
        return true;
    }
    return offset + 2U < value.size() &&
           std::isalpha(static_cast<unsigned char>(value[offset])) != 0 &&
           value[offset + 1U] == ':' &&
           (value[offset + 2U] == '\\' || value[offset + 2U] == '/');
}

bool starts_pci_address(std::string_view value, std::size_t offset)
{
    constexpr std::size_t kPciAddressLength = 12U;
    if (value.size() - offset < kPciAddressLength) {
        return false;
    }
    constexpr std::size_t separators[] = {4U, 7U, 10U};
    for (std::size_t index = 0U; index < kPciAddressLength; ++index) {
        if (index == separators[0] || index == separators[1]) {
            if (value[offset + index] != ':') {
                return false;
            }
        } else if (index == separators[2]) {
            if (value[offset + index] != '.') {
                return false;
            }
        } else if (!is_hex(value[offset + index])) {
            return false;
        }
    }
    return true;
}

std::size_t base64url_identifier_end(std::string_view value,
                                     std::size_t offset)
{
    bool has_upper = false;
    bool has_lower = false;
    bool has_digit = false;
    std::size_t end = offset;
    while (end < value.size()) {
        const unsigned char byte = static_cast<unsigned char>(value[end]);
        if (std::isalnum(byte) == 0 && value[end] != '-' && value[end] != '_') {
            break;
        }
        has_upper = has_upper || std::isupper(byte) != 0;
        has_lower = has_lower || std::islower(byte) != 0;
        has_digit = has_digit || std::isdigit(byte) != 0;
        ++end;
    }
    return end - offset >= 32U && has_upper && has_lower && has_digit
        ? end : offset;
}

std::size_t token_end(std::string_view value, std::size_t offset)
{
    while (offset < value.size() &&
           std::isspace(static_cast<unsigned char>(value[offset])) == 0 &&
           value[offset] != '"' && value[offset] != '\'') {
        ++offset;
    }
    return offset;
}

bool valid_hex_digest(std::string_view value, std::size_t length)
{
    if (value.size() != length) {
        return false;
    }
    for (const char character : value) {
        if (!is_hex(character)) {
            return false;
        }
    }
    return true;
}

bool valid_uuid(std::string_view value)
{
    return value.size() == 36U && starts_uuid(value, 0U);
}

void append_json_string(std::ostringstream& output, std::string_view value)
{
    output << '"';
    for (const char character : value) {
        const unsigned char byte = static_cast<unsigned char>(character);
        switch (byte) {
        case '"': output << "\\\""; break;
        case '\\': output << "\\\\"; break;
        case '\n': output << "\\n"; break;
        case '\r': output << "\\r"; break;
        case '\t': output << "\\t"; break;
        default:
            if (byte < 0x20U || byte >= 0x80U) {
                output << "\\u" << std::hex << std::setw(4)
                       << std::setfill('0') << static_cast<unsigned>(byte)
                       << std::dec;
            } else {
                output << character;
            }
        }
    }
    output << '"';
}

void append_vector(std::ostringstream& output,
                   const BackendSelfTestVectorReport& vector,
                   std::uint64_t expected_candidates)
{
    output << "{\"expected_candidates\":" << expected_candidates
           << ",\"actual_candidates\":" << vector.candidates_tested
           << ",\"candidates_found\":" << vector.candidates_found << '}';
}

void append_test(std::ostringstream& output,
                 const BackendSelfTestReport& report,
                 std::uint64_t expected_positive_candidates)
{
    output << "{\"positive\":";
    append_vector(output, report.positive, expected_positive_candidates);
    output << ",\"negative\":";
    append_vector(output, report.negative, 1U);
    output << '}';
}

void append_conformance(
    std::ostringstream& output,
    const std::optional<BackendConformanceTestReport>& report)
{
    if (!report) {
        output << "null";
        return;
    }
    output << "{\"vector_set\":\"backend-conformance-v1\",\"smoke\":";
    append_test(output, report->smoke, 1U);
    output << ",\"maximum_fibre\":";
    append_test(output, report->maximum_fibre, cmd05::kMaximumFibreSize);
    output << '}';
}

void append_sanitized_string(std::ostringstream& output,
                             std::string_view value)
{
    append_json_string(output, sanitize_field_diagnostic_text(value));
}

}  // namespace

std::string sanitize_field_diagnostic_text(std::string_view value)
{
    std::string output;
    output.reserve(value.size() < kMaximumTextBytes
                       ? value.size() : kMaximumTextBytes);
    std::size_t offset = 0U;
    while (offset < value.size() && output.size() < kMaximumTextBytes) {
        if (starts_uuid(value, offset)) {
            output += "[redacted-uuid]";
            offset += 36U;
            continue;
        }
        if (starts_absolute_path(value, offset)) {
            output += "[redacted-path]";
            offset = token_end(value, offset);
            continue;
        }
        if (starts_pci_address(value, offset)) {
            output += "[redacted-pci-address]";
            offset += 12U;
            continue;
        }
        const std::size_t identifier_end =
            base64url_identifier_end(value, offset);
        if (identifier_end != offset) {
            output += "[redacted-credential-like-token]";
            offset = identifier_end;
            continue;
        }
        if (is_hex(value[offset])) {
            std::size_t end = offset;
            while (end < value.size() && is_hex(value[end])) {
                ++end;
            }
            if (end - offset >= 16U) {
                output += "[redacted-hex-identifier]";
                offset = end;
                continue;
            }
        }
        const unsigned char byte = static_cast<unsigned char>(value[offset]);
        output.push_back(byte < 0x20U ? ' ' : value[offset]);
        ++offset;
    }
    if (offset < value.size()) {
        constexpr std::string_view suffix = "[truncated]";
        if (output.size() + suffix.size() > kMaximumTextBytes) {
            output.resize(kMaximumTextBytes - suffix.size());
        }
        output += suffix;
    }
    return output;
}

gpu::ExecutionProfile diagnostic_execution_profile(
    std::string_view provider_kind)
{
    if (provider_kind == "hip") {
        return gpu::kHipExecutionProfile;
    }
    if (provider_kind == "sycl") {
        return gpu::kSyclExecutionProfile;
    }
    if (provider_kind == "metal") {
        return gpu::kMetalExecutionProfile;
    }
    return gpu::ExecutionProfile{};
}

std::uint64_t diagnostic_maximum_device_allocation_bytes(
    std::string_view provider_kind)
{
    const gpu::ExecutionProfile profile =
        diagnostic_execution_profile(provider_kind);
    if (profile.maximum_work_records == 0U) {
        return 0U;
    }
    constexpr std::uint64_t kPairChoiceBytes =
        UINT64_C(3) * UINT64_C(65536) * sizeof(std::uint16_t);
    constexpr std::uint64_t kRoundConstantBytes = UINT64_C(56) * 2U;
    constexpr std::uint64_t kTargetAndCounterBytes = 16U;
    return profile.maximum_work_records * sizeof(gpu::FibreWork) +
           static_cast<std::uint64_t>(gpu::kFibreMatchCapacity) *
               sizeof(gpu::FibreMatch) +
           kPairChoiceBytes + kRoundConstantBytes + kTargetAndCounterBytes;
}

std::string diagnostic_device_class(std::string_view provider_kind,
                                    unsigned compute_major,
                                    unsigned compute_minor)
{
    if (provider_kind == "hip") {
        return "amd-gcn-" + std::to_string(compute_major) + "." +
               std::to_string(compute_minor);
    }
    if (provider_kind == "sycl") {
        return "intel-level-zero-gpu";
    }
    if (provider_kind == "cuda") {
        return "nvidia-sm-" + std::to_string(compute_major) + "." +
               std::to_string(compute_minor);
    }
    if (provider_kind == "metal") {
        return "apple-metal-" + std::to_string(compute_major);
    }
    return "unknown-gpu-class";
}

std::string serialize_field_diagnostic_bundle(
    const FieldDiagnosticBundle& bundle)
{
    if (!valid_hex_digest(bundle.artifact_sha256, 64U)) {
        throw std::invalid_argument(
            "field diagnostic artifact SHA-256 must contain 64 hex digits");
    }
    if (bundle.source_revision != "unknown" &&
        !valid_hex_digest(bundle.source_revision, 40U) &&
        !valid_hex_digest(bundle.source_revision, 64U)) {
        throw std::invalid_argument(
            "field diagnostic source revision is malformed");
    }
    if (bundle.node_id && !valid_uuid(*bundle.node_id)) {
        throw std::invalid_argument("field diagnostic node UUID is malformed");
    }
    if (bundle.discovery_diagnostics.size() > kMaximumDiagnosticEntries ||
        bundle.executors.size() > kMaximumDiagnosticEntries) {
        throw std::length_error("field diagnostic entry limit exceeded");
    }
    if (bundle.status != "pass" && bundle.status != "fail") {
        throw std::invalid_argument(
            "field diagnostic bundle status must be pass or fail");
    }

    std::ostringstream output;
    output << "{\"schema_version\":1,\"privacy_notice\":";
    append_json_string(
        output,
        "Review before sharing. The optional node UUID links this report to "
        "server-side activity; credentials and physical device IDs are excluded.");
    output << ",\"captured_at_utc\":";
    append_sanitized_string(output, bundle.captured_at_utc);
    output << ",\"status\":";
    append_json_string(output, bundle.status);
    output << ",\"worker\":{\"version\":";
    append_json_string(output, bundle.worker_version);
    output << ",\"source_revision\":";
    append_json_string(output, bundle.source_revision);
    output << ",\"artifact_sha256\":";
    append_json_string(output, bundle.artifact_sha256);
    output << "},\"node_uuid\":";
    if (bundle.node_id) {
        append_json_string(output, *bundle.node_id);
    } else {
        output << "null";
    }
    output << ",\"system\":{\"operating_system\":";
    append_sanitized_string(output, bundle.system.operating_system);
    output << ",\"kernel_version\":";
    append_sanitized_string(output, bundle.system.kernel_version);
    output << ",\"process_architecture\":";
    append_sanitized_string(output, bundle.system.process_architecture);
    output << ",\"loader_runtime\":";
    append_sanitized_string(output, bundle.system.loader_runtime);
    output << "},\"discovery_diagnostics\":[";
    for (std::size_t index = 0U;
         index < bundle.discovery_diagnostics.size(); ++index) {
        if (index != 0U) {
            output << ',';
        }
        append_sanitized_string(output, bundle.discovery_diagnostics[index]);
    }
    output << "],\"recent_log_tail\":[";
    std::vector<std::string_view> recent_log_tail;
    for (const std::string& diagnostic : bundle.discovery_diagnostics) {
        recent_log_tail.push_back(diagnostic);
    }
    for (const FieldDiagnosticExecutor& executor : bundle.executors) {
        for (const std::string& error : executor.error_chain) {
            recent_log_tail.push_back(error);
        }
    }
    const std::size_t first_log = recent_log_tail.size() > 16U
        ? recent_log_tail.size() - 16U : 0U;
    for (std::size_t index = first_log; index < recent_log_tail.size(); ++index) {
        if (index != first_log) {
            output << ',';
        }
        append_sanitized_string(output, recent_log_tail[index]);
    }
    output << "],\"executors\":[";
    for (std::size_t index = 0U; index < bundle.executors.size(); ++index) {
        const FieldDiagnosticExecutor& executor = bundle.executors[index];
        if (index != 0U) {
            output << ',';
        }
        if (executor.status != "pass" && executor.status != "fail") {
            throw std::invalid_argument(
                "field diagnostic executor status must be pass or fail");
        }
        constexpr std::uint64_t kMaximumDurationMs =
            UINT64_C(24) * 60U * 60U * 1000U;
        if (executor.first_run_duration_ms > kMaximumDurationMs ||
            executor.repeated_run_duration_ms > kMaximumDurationMs) {
            throw std::length_error(
                "field diagnostic stage duration exceeds 24 hours");
        }
        output << "{\"provider_kind\":";
        append_sanitized_string(output, executor.provider_kind);
        output << ",\"device_class\":";
        append_sanitized_string(output, executor.device_class);
        output << ",\"backend_version\":";
        append_sanitized_string(output, executor.backend_version);
        output << ",\"configuration_fingerprint\":";
        append_sanitized_string(output, executor.configuration_fingerprint);
        output << ",\"execution_limits\":{\"work_group_size\":"
               << executor.execution_profile.work_group_size
               << ",\"maximum_work_records\":"
               << executor.execution_profile.maximum_work_records
               << ",\"maximum_candidates_per_launch\":"
               << executor.execution_profile.maximum_candidates
               << ",\"maximum_device_allocation_bytes\":"
               << executor.maximum_device_allocation_bytes
               << "},\"status\":";
        append_json_string(output, executor.status);
        output << ",\"failed_stage\":";
        if (executor.failed_stage.empty()) {
            output << "null";
        } else {
            append_sanitized_string(output, executor.failed_stage);
        }
        output << ",\"failure_class\":";
        if (executor.failure_class.empty()) {
            output << "null";
        } else {
            append_sanitized_string(output, executor.failure_class);
        }
        output << ",\"error_chain\":[";
        if (executor.error_chain.size() > kMaximumDiagnosticEntries) {
            throw std::length_error(
                "field diagnostic error-chain limit exceeded");
        }
        for (std::size_t error_index = 0U;
             error_index < executor.error_chain.size(); ++error_index) {
            if (error_index != 0U) {
                output << ',';
            }
            append_sanitized_string(output, executor.error_chain[error_index]);
        }
        output << "],\"first_run_duration_ms\":"
               << executor.first_run_duration_ms
               << ",\"repeated_run_duration_ms\":"
               << executor.repeated_run_duration_ms
               << ",\"repeatability\":";
        append_sanitized_string(output, executor.repeatability);
        output << ",\"first_run\":";
        append_conformance(output, executor.first_run);
        output << ",\"repeated_run\":";
        append_conformance(output, executor.repeated_run);
        output << '}';
    }
    output << "]}";
    const std::string document = output.str();
    if (document.size() > kMaximumBundleBytes) {
        throw std::length_error("field diagnostic bundle exceeds 64 KiB");
    }
    return document;
}

}  // namespace keysearcher
