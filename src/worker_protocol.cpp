/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Focused decoder for worker API v1 responses. The control plane is the only
 * JSON producer consumed here, so the implementation deliberately supports the
 * scalar field types used by that contract instead of embedding a general JSON
 * object model. Property scanning understands string boundaries and escapes;
 * values used by the protocol are required to use their canonical unescaped
 * representation. Duplicate required properties are rejected because choosing
 * one would make version and work identity checks ambiguous.
 */
#include "worker_protocol.hpp"

#include <cctype>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace keysearcher::worker_protocol {
namespace {

struct Property {
    std::size_t value_position;
};

bool is_value_terminator(char value)
{
    return value == ',' || value == '}' || value == ']' ||
           std::isspace(static_cast<unsigned char>(value)) != 0;
}

std::size_t skip_string(std::string_view json, std::size_t opening_quote)
{
    bool escaped = false;
    for (std::size_t position = opening_quote + 1U; position < json.size();
         ++position) {
        const char value = json[position];
        if (escaped) {
            escaped = false;
        } else if (value == '\\') {
            escaped = true;
        } else if (value == '"') {
            return position;
        } else if (static_cast<unsigned char>(value) < 0x20U) {
            throw std::runtime_error("server response contains a control character in a string");
        }
    }
    throw std::runtime_error("server response contains an unterminated string");
}

std::optional<Property> find_property(std::string_view json,
                                      std::string_view requested_name)
{
    std::optional<Property> found;
    for (std::size_t position = 0U; position < json.size(); ++position) {
        if (json[position] != '"') {
            continue;
        }
        const std::size_t end = skip_string(json, position);
        std::size_t separator = end + 1U;
        while (separator < json.size() &&
               std::isspace(static_cast<unsigned char>(json[separator])) != 0) {
            ++separator;
        }
        if (separator >= json.size() || json[separator] != ':') {
            position = end;
            continue;
        }
        const std::string_view name = json.substr(position + 1U, end - position - 1U);
        if (name == requested_name) {
            std::size_t value = separator + 1U;
            while (value < json.size() &&
                   std::isspace(static_cast<unsigned char>(json[value])) != 0) {
                ++value;
            }
            if (value == json.size()) {
                throw std::runtime_error("server response has an empty field: " +
                                         std::string(requested_name));
            }
            if (found) {
                throw std::runtime_error("server response duplicates field: " +
                                         std::string(requested_name));
            }
            found = Property{value};
        }
        position = end;
    }
    return found;
}

Property require_property(std::string_view json, std::string_view name)
{
    const std::optional<Property> property = find_property(json, name);
    if (!property) {
        throw std::runtime_error("server response omits field: " + std::string(name));
    }
    return *property;
}

std::string string_property(std::string_view json, std::string_view name)
{
    const std::size_t value = require_property(json, name).value_position;
    if (json[value] != '"') {
        throw std::runtime_error("server response field is not a string: " +
                                 std::string(name));
    }
    const std::size_t end = skip_string(json, value);
    const std::string_view contents = json.substr(value + 1U, end - value - 1U);
    if (contents.find('\\') != std::string_view::npos) {
        throw std::runtime_error("server response field requires unsupported escaping: " +
                                 std::string(name));
    }
    return std::string(contents);
}

std::uint64_t unsigned_property(std::string_view json, std::string_view name)
{
    std::size_t position = require_property(json, name).value_position;
    if (json[position] < '0' || json[position] > '9') {
        throw std::runtime_error("server response field is not unsigned: " +
                                 std::string(name));
    }
    std::uint64_t result = 0U;
    while (position < json.size() && json[position] >= '0' &&
           json[position] <= '9') {
        const unsigned digit = static_cast<unsigned>(json[position] - '0');
        if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10U) {
            throw std::runtime_error("server response integer overflow: " +
                                     std::string(name));
        }
        result = result * 10U + digit;
        ++position;
    }
    if (position < json.size() && !is_value_terminator(json[position])) {
        throw std::runtime_error("server response field has a malformed integer: " +
                                 std::string(name));
    }
    return result;
}

bool matches_literal(std::string_view json, std::size_t position,
                     std::string_view literal)
{
    const std::size_t end = position + literal.size();
    return json.substr(position, literal.size()) == literal &&
           (end == json.size() || is_value_terminator(json[end]));
}

bool boolean_property(std::string_view json, std::string_view name)
{
    const std::size_t position = require_property(json, name).value_position;
    if (matches_literal(json, position, "true")) {
        return true;
    }
    if (matches_literal(json, position, "false")) {
        return false;
    }
    throw std::runtime_error("server response field is not Boolean: " +
                             std::string(name));
}

bool looks_like_uuid(std::string_view value)
{
    if (value.size() != 36U) {
        return false;
    }
    for (std::size_t index = 0U; index < value.size(); ++index) {
        const bool separator =
            index == 8U || index == 13U || index == 18U || index == 23U;
        if ((separator && value[index] != '-') ||
            (!separator &&
             std::isxdigit(static_cast<unsigned char>(value[index])) == 0)) {
            return false;
        }
    }
    return true;
}

std::string uuid_property(std::string_view json, std::string_view name)
{
    std::string value = string_property(json, name);
    if (!looks_like_uuid(value)) {
        throw std::runtime_error("server response field is not a UUID: " +
                                 std::string(name));
    }
    return value;
}

unsigned hexadecimal_digit(char value)
{
    if (value >= '0' && value <= '9') {
        return static_cast<unsigned>(value - '0');
    }
    if (value >= 'a' && value <= 'f') {
        return static_cast<unsigned>(value - 'a' + 10);
    }
    throw std::runtime_error("server target contains non-lowercase hexadecimal");
}

cmd05::Output target_property(std::string_view json)
{
    const std::string text = string_property(json, "target");
    if (text.size() != 16U) {
        throw std::runtime_error("server target is not eight bytes");
    }
    cmd05::Output output{};
    for (std::size_t index = 0U; index < output.size(); ++index) {
        output[index] = static_cast<std::uint8_t>(
            (hexadecimal_digit(text[index * 2U]) << 4U) |
            hexadecimal_digit(text[index * 2U + 1U]));
    }
    return output;
}

void validate_interval(std::uint64_t first_group, std::uint64_t end_group,
                       std::uint64_t candidate_count, std::string_view subject)
{
    if (first_group >= end_group ||
        cmd05::candidate_count(first_group, end_group) != candidate_count) {
        throw std::runtime_error("server " + std::string(subject) +
                                 " is internally inconsistent");
    }
}

std::string quote_json(std::string_view value)
{
    std::string encoded{"\""};
    encoded.reserve(value.size() + 2U);
    constexpr char hexadecimal[] = "0123456789abcdef";
    for (const char character : value) {
        const unsigned char byte = static_cast<unsigned char>(character);
        switch (byte) {
        case '"':
            encoded += "\\\"";
            break;
        case '\\':
            encoded += "\\\\";
            break;
        case '\b':
            encoded += "\\b";
            break;
        case '\f':
            encoded += "\\f";
            break;
        case '\n':
            encoded += "\\n";
            break;
        case '\r':
            encoded += "\\r";
            break;
        case '\t':
            encoded += "\\t";
            break;
        default:
            if (byte < 0x20U) {
                encoded += "\\u00";
                encoded.push_back(hexadecimal[byte >> 4U]);
                encoded.push_back(hexadecimal[byte & 0x0FU]);
            } else {
                encoded.push_back(static_cast<char>(byte));
            }
            break;
        }
    }
    encoded.push_back('"');
    return encoded;
}

std::string hexadecimal_key(const cmd05::Key& key)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const std::uint8_t byte : key) {
        output << std::setw(2) << static_cast<unsigned>(byte);
    }
    return output.str();
}

StoredAssignment parse_assignment(std::string_view response)
{
    StoredAssignment assignment{
        uuid_property(response, "assignment_id"),
        uuid_property(response, "work_unit_id"),
        uuid_property(response, "campaign_id"),
        unsigned_property(response, "campaign_version"),
        unsigned_property(response, "generator_version"),
        string_property(response, "lease_expires_at"),
        unsigned_property(response, "first_group"),
        unsigned_property(response, "end_group"),
        unsigned_property(response, "candidate_count"),
        unsigned_property(response, "heartbeat_interval_seconds"),
        target_property(response),
    };
    if (assignment.campaign_version == 0U) {
        throw std::runtime_error("server assignment has campaign version zero");
    }
    if (assignment.generator_version != kSupportedGeneratorVersion) {
        throw std::runtime_error(
            "server assignment requires unsupported generator version " +
            std::to_string(assignment.generator_version));
    }
    if (assignment.lease_expires_at.empty()) {
        throw std::runtime_error("server assignment has an empty lease expiry");
    }
    validate_interval(assignment.first_group, assignment.end_group,
                      assignment.candidate_count, "assignment");
    return assignment;
}

Diagnostic parse_diagnostic(std::string_view response)
{
    Diagnostic diagnostic{
        string_property(response, "diagnostic_id"),
        unsigned_property(response, "configuration_generation"),
        target_property(response),
        unsigned_property(response, "first_group"),
        unsigned_property(response, "end_group"),
        unsigned_property(response, "candidate_count"),
    };
    if (diagnostic.diagnostic_id.empty() ||
        diagnostic.configuration_generation == 0U) {
        throw std::runtime_error("server diagnostic has an invalid identity");
    }
    validate_interval(diagnostic.first_group, diagnostic.end_group,
                      diagnostic.candidate_count, "diagnostic");
    return diagnostic;
}

}  // namespace

Work parse_work(std::string_view response)
{
    if (find_property(response, "diagnostic_id")) {
        return parse_diagnostic(response);
    }
    return parse_assignment(response);
}

std::string parse_assignment_state(std::string_view response,
                                   std::string_view expected_assignment_id)
{
    if (uuid_property(response, "assignment_id") != expected_assignment_id) {
        throw std::runtime_error(
            "server assignment-state response names a different assignment");
    }
    return string_property(response, "state");
}

bool parse_diagnostic_passed(std::string_view response)
{
    return boolean_property(response, "passed");
}

std::string serialize_node_registration(const WorkerIdentity& identity)
{
    return "{\"node_id\":" + quote_json(identity.node_id) +
           ",\"credential\":" + quote_json(identity.credential) + "}";
}

std::string serialize_executor_registration(
    std::string_view backend_kind, std::string_view worker_version,
    std::string_view backend_version, std::string_view configuration_fingerprint)
{
    return "{\"backend_kind\":" + quote_json(backend_kind) +
           ",\"worker_version\":" + quote_json(worker_version) +
           ",\"backend_version\":" + quote_json(backend_version) +
           ",\"configuration_fingerprint\":" +
           quote_json(configuration_fingerprint) + "}";
}

std::string serialize_benchmark(std::uint64_t candidates_per_second)
{
    return "{\"candidates_per_second\":" +
           std::to_string(candidates_per_second) + "}";
}

std::string serialize_diagnostic_result(
    std::uint64_t configuration_generation,
    const std::optional<cmd05::Key>& candidate)
{
    std::string result = "{\"configuration_generation\":" +
                         std::to_string(configuration_generation);
    if (candidate) {
        result += ",\"outcome\":\"candidate_reported\",\"candidate\":" +
                  quote_json(hexadecimal_key(*candidate));
    } else {
        result += ",\"outcome\":\"not_found\"";
    }
    result.push_back('}');
    return result;
}

std::string serialize_candidate(const cmd05::Key& candidate)
{
    return "{\"candidate\":" + quote_json(hexadecimal_key(candidate)) + "}";
}

std::string serialize_completion(CompletionOutcome outcome,
                                 std::uint64_t candidates_tested,
                                 std::uint64_t elapsed_ms)
{
    std::string_view wire_outcome;
    switch (outcome) {
    case CompletionOutcome::not_found:
        wire_outcome = "not_found";
        break;
    case CompletionOutcome::candidate_reported:
        wire_outcome = "candidate_reported";
        break;
    case CompletionOutcome::execution_error:
        wire_outcome = "execution_error";
        break;
    }
    return "{\"outcome\":" + quote_json(wire_outcome) +
           ",\"candidates_tested\":" + std::to_string(candidates_tested) +
           ",\"elapsed_ms\":" + std::to_string(elapsed_ms) + "}";
}

std::string serialize_heartbeat(std::uint64_t groups_completed)
{
    return "{\"groups_completed\":" + std::to_string(groups_completed) + "}";
}

}  // namespace keysearcher::worker_protocol
