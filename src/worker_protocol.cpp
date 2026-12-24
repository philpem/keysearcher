/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Focused decoder for worker API v1 responses. The control plane is the only
 * JSON producer consumed here, so the implementation deliberately supports the
 * scalar field types used by that contract instead of embedding a general JSON
 * object model. A bounded syntax pass validates the complete top-level object
 * and records only its direct properties; protocol values then use their
 * canonical unescaped representation. Duplicate required properties are
 * rejected because choosing one would make version and work identity checks
 * ambiguous.
 */
#include "worker_protocol.hpp"

#include <cctype>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace keysearcher::worker_protocol {
namespace {

struct Property {
    std::string_view name;
    std::size_t value_position;
    std::size_t value_end;
};

class JsonParser {
public:
    explicit JsonParser(std::string_view input) : input_(input) {}

    std::vector<Property> parse_top_level_object()
    {
        std::vector<Property> properties;
        skip_whitespace();
        parse_object(0U, &properties);
        skip_whitespace();
        if (position_ != input_.size()) {
            fail("trailing content after the top-level object");
        }
        return properties;
    }

private:
    static constexpr unsigned kMaximumNestingDepth = 64U;

    [[noreturn]] void fail(std::string_view detail) const
    {
        throw std::runtime_error(
            "server response contains malformed JSON at byte " +
            std::to_string(position_) + ": " + std::string(detail));
    }

    void skip_whitespace()
    {
        while (position_ < input_.size() &&
               (input_[position_] == ' ' || input_[position_] == '\t' ||
                input_[position_] == '\r' || input_[position_] == '\n')) {
            ++position_;
        }
    }

    bool consume(char expected)
    {
        if (position_ < input_.size() && input_[position_] == expected) {
            ++position_;
            return true;
        }
        return false;
    }

    static bool hexadecimal(char value)
    {
        return (value >= '0' && value <= '9') ||
               (value >= 'a' && value <= 'f') ||
               (value >= 'A' && value <= 'F');
    }

    std::size_t parse_string()
    {
        if (!consume('"')) {
            fail("expected a string");
        }
        while (position_ < input_.size()) {
            const unsigned char value =
                static_cast<unsigned char>(input_[position_++]);
            if (value == '"') {
                return position_;
            }
            if (value < 0x20U) {
                fail("control character in a string");
            }
            if (value != '\\') {
                continue;
            }
            if (position_ == input_.size()) {
                fail("unterminated string escape");
            }
            const char escape = input_[position_++];
            if (escape == '"' || escape == '\\' || escape == '/' ||
                escape == 'b' || escape == 'f' || escape == 'n' ||
                escape == 'r' || escape == 't') {
                continue;
            }
            if (escape != 'u') {
                fail("invalid string escape");
            }
            for (unsigned digit = 0U; digit < 4U; ++digit) {
                if (position_ == input_.size() ||
                    !hexadecimal(input_[position_])) {
                    fail("invalid Unicode string escape");
                }
                ++position_;
            }
        }
        fail("unterminated string");
    }

    void parse_number()
    {
        static_cast<void>(consume('-'));
        if (consume('0')) {
            if (position_ < input_.size() && input_[position_] >= '0' &&
                input_[position_] <= '9') {
                fail("leading zero in a number");
            }
        } else {
            if (position_ == input_.size() || input_[position_] < '1' ||
                input_[position_] > '9') {
                fail("invalid number");
            }
            while (position_ < input_.size() && input_[position_] >= '0' &&
                   input_[position_] <= '9') {
                ++position_;
            }
        }
        if (consume('.')) {
            const std::size_t first_fraction_digit = position_;
            while (position_ < input_.size() && input_[position_] >= '0' &&
                   input_[position_] <= '9') {
                ++position_;
            }
            if (position_ == first_fraction_digit) {
                fail("fraction has no digits");
            }
        }
        if (position_ < input_.size() &&
            (input_[position_] == 'e' || input_[position_] == 'E')) {
            ++position_;
            if (position_ < input_.size() &&
                (input_[position_] == '+' || input_[position_] == '-')) {
                ++position_;
            }
            const std::size_t first_exponent_digit = position_;
            while (position_ < input_.size() && input_[position_] >= '0' &&
                   input_[position_] <= '9') {
                ++position_;
            }
            if (position_ == first_exponent_digit) {
                fail("exponent has no digits");
            }
        }
    }

    void parse_literal(std::string_view literal)
    {
        if (input_.substr(position_, literal.size()) != literal) {
            fail("invalid literal");
        }
        position_ += literal.size();
    }

    void parse_array(unsigned depth)
    {
        static_cast<void>(consume('['));
        skip_whitespace();
        if (consume(']')) {
            return;
        }
        for (;;) {
            parse_value(depth + 1U);
            skip_whitespace();
            if (consume(']')) {
                return;
            }
            if (!consume(',')) {
                fail("expected ',' or ']' in an array");
            }
            skip_whitespace();
        }
    }

    void parse_object(unsigned depth, std::vector<Property>* properties)
    {
        if (!consume('{')) {
            fail("expected an object");
        }
        skip_whitespace();
        if (consume('}')) {
            return;
        }
        for (;;) {
            const std::size_t name_start = position_;
            const std::size_t after_name = parse_string();
            const std::string_view name = input_.substr(
                name_start + 1U, after_name - name_start - 2U);
            skip_whitespace();
            if (!consume(':')) {
                fail("expected ':' after an object property name");
            }
            skip_whitespace();
            const std::size_t value_start = position_;
            parse_value(depth + 1U);
            if (properties != nullptr) {
                properties->push_back(
                    Property{name, value_start, position_});
            }
            skip_whitespace();
            if (consume('}')) {
                return;
            }
            if (!consume(',')) {
                fail("expected ',' or '}' in an object");
            }
            skip_whitespace();
        }
    }

    void parse_value(unsigned depth)
    {
        if (depth > kMaximumNestingDepth) {
            fail("JSON nesting is too deep");
        }
        if (position_ == input_.size()) {
            fail("missing value");
        }
        switch (input_[position_]) {
        case '"':
            static_cast<void>(parse_string());
            return;
        case '{':
            parse_object(depth, nullptr);
            return;
        case '[':
            parse_array(depth);
            return;
        case 't':
            parse_literal("true");
            return;
        case 'f':
            parse_literal("false");
            return;
        case 'n':
            parse_literal("null");
            return;
        default:
            if (input_[position_] == '-' ||
                (input_[position_] >= '0' && input_[position_] <= '9')) {
                parse_number();
                return;
            }
            fail("invalid value");
        }
    }

    const std::string_view input_;
    std::size_t position_ = 0U;
};

class JsonObject {
public:
    explicit JsonObject(std::string_view json)
        : json_(json), properties_(JsonParser(json).parse_top_level_object())
    {
    }

    std::string_view json() const { return json_; }
    const std::vector<Property>& properties() const { return properties_; }

private:
    std::string_view json_;
    std::vector<Property> properties_;
};

std::optional<Property> find_property(const JsonObject& object,
                                      std::string_view requested_name)
{
    std::optional<Property> found;
    for (const Property& property : object.properties()) {
        if (property.name != requested_name) {
            continue;
        }
        if (found) {
            throw std::runtime_error("server response duplicates field: " +
                                     std::string(requested_name));
        }
        found = property;
    }
    return found;
}

Property require_property(const JsonObject& object, std::string_view name)
{
    const std::optional<Property> property = find_property(object, name);
    if (!property) {
        throw std::runtime_error("server response omits field: " + std::string(name));
    }
    return *property;
}

JsonObject object_property(const JsonObject& object, std::string_view name)
{
    const Property property = require_property(object, name);
    const std::string_view value = object.json().substr(
        property.value_position, property.value_end - property.value_position);
    if (value.empty() || value.front() != '{') {
        throw std::runtime_error("server response field is not an object: " +
                                 std::string(name));
    }
    return JsonObject(value);
}

std::string string_property(const JsonObject& object, std::string_view name)
{
    const Property property = require_property(object, name);
    const std::string_view json = object.json();
    const std::size_t value = property.value_position;
    if (json[value] != '"') {
        throw std::runtime_error("server response field is not a string: " +
                                 std::string(name));
    }
    const std::string_view contents = json.substr(
        value + 1U, property.value_end - value - 2U);
    if (contents.find('\\') != std::string_view::npos) {
        throw std::runtime_error("server response field requires unsupported escaping: " +
                                 std::string(name));
    }
    return std::string(contents);
}

std::uint64_t unsigned_property(const JsonObject& object, std::string_view name)
{
    const Property property = require_property(object, name);
    const std::string_view json = object.json();
    std::size_t position = property.value_position;
    if (json[position] < '0' || json[position] > '9') {
        throw std::runtime_error("server response field is not unsigned: " +
                                 std::string(name));
    }
    std::uint64_t result = 0U;
    while (position < property.value_end && json[position] >= '0' &&
           json[position] <= '9') {
        const unsigned digit = static_cast<unsigned>(json[position] - '0');
        if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10U) {
            throw std::runtime_error("server response integer overflow: " +
                                     std::string(name));
        }
        result = result * 10U + digit;
        ++position;
    }
    if (position != property.value_end) {
        throw std::runtime_error("server response field has a malformed integer: " +
                                 std::string(name));
    }
    return result;
}

bool boolean_property(const JsonObject& object, std::string_view name)
{
    const Property property = require_property(object, name);
    const std::string_view value = object.json().substr(
        property.value_position, property.value_end - property.value_position);
    if (value == "true") {
        return true;
    }
    if (value == "false") {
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

std::string uuid_property(const JsonObject& object, std::string_view name)
{
    std::string value = string_property(object, name);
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

cmd05::Output target_property(const JsonObject& object)
{
    const std::string text = string_property(object, "target");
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

StoredAssignment parse_assignment(const JsonObject& response)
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
    if (assignment.heartbeat_interval_seconds <
            kMinimumHeartbeatIntervalSeconds ||
        assignment.heartbeat_interval_seconds >
            kMaximumHeartbeatIntervalSeconds) {
        throw std::runtime_error(
            "server assignment heartbeat interval must be between " +
            std::to_string(kMinimumHeartbeatIntervalSeconds) + " and " +
            std::to_string(kMaximumHeartbeatIntervalSeconds) + " seconds");
    }
    validate_interval(assignment.first_group, assignment.end_group,
                      assignment.candidate_count, "assignment");
    return assignment;
}

Diagnostic parse_diagnostic(const JsonObject& response)
{
    Diagnostic diagnostic{
        string_property(response, "diagnostic_id"),
        unsigned_property(response, "configuration_generation"),
        target_property(response),
        unsigned_property(response, "first_group"),
        unsigned_property(response, "end_group"),
        unsigned_property(response, "candidate_count"),
    };
    if (diagnostic.diagnostic_id.empty()) {
        throw std::runtime_error("server diagnostic has an empty diagnostic_id");
    }
    validate_interval(diagnostic.first_group, diagnostic.end_group,
                      diagnostic.candidate_count, "diagnostic");
    return diagnostic;
}

}  // namespace

Work parse_work(std::string_view response)
{
    const JsonObject object(response);
    const bool has_assignment = find_property(object, "assignment").has_value();
    const bool has_diagnostic = find_property(object, "diagnostic").has_value();
    if (has_assignment == has_diagnostic) {
        throw std::runtime_error(
            "server work response must contain exactly one assignment or diagnostic");
    }
    if (has_diagnostic) {
        return parse_diagnostic(object_property(object, "diagnostic"));
    }
    return parse_assignment(object_property(object, "assignment"));
}

std::string parse_assignment_state(std::string_view response,
                                   std::string_view expected_assignment_id)
{
    const JsonObject object(response);
    if (uuid_property(object, "assignment_id") != expected_assignment_id) {
        throw std::runtime_error(
            "server assignment-state response names a different assignment");
    }
    return string_property(object, "state");
}

std::string parse_problem_code(std::string_view response)
{
    return string_property(JsonObject(response), "code");
}

bool parse_diagnostic_passed(std::string_view response)
{
    return boolean_property(JsonObject(response), "passed");
}

std::string parse_profile_path(std::string_view response,
                               std::string_view expected_node_id)
{
    const std::string path = string_property(JsonObject(response), "profile_path");
    const std::string prefix = "/nodes/" + std::string(expected_node_id) +
                               "/profile?token=";
    if (path.rfind(prefix, 0U) != 0U || path.size() == prefix.size()) {
        throw std::runtime_error("server returned an invalid node profile path");
    }
    for (std::size_t index = prefix.size(); index < path.size(); ++index) {
        const char character = path[index];
        const bool token_character =
            (character >= 'A' && character <= 'Z') ||
            (character >= 'a' && character <= 'z') ||
            (character >= '0' && character <= '9') || character == '_' ||
            character == '-';
        if (!token_character) {
            throw std::runtime_error(
                "server returned an invalid node profile token");
        }
    }
    return path;
}

std::string serialize_node_registration(const WorkerIdentity& identity)
{
    return "{\"node_id\":" + quote_json(identity.node_id) +
           ",\"credential\":" + quote_json(identity.credential) + "}";
}

std::string serialize_executor_registration(
    std::string_view backend_kind, std::string_view worker_version,
    std::string_view backend_version, std::string_view configuration_fingerprint,
    std::string_view hardware_model)
{
    return "{\"backend_kind\":" + quote_json(backend_kind) +
           ",\"worker_version\":" + quote_json(worker_version) +
           ",\"backend_version\":" + quote_json(backend_version) +
           ",\"configuration_fingerprint\":" +
           quote_json(configuration_fingerprint) + ",\"hardware_model\":" +
           quote_json(hardware_model) + "}";
}

std::string serialize_benchmark(std::uint64_t candidates_per_second)
{
    return "{\"candidates_per_second\":" +
           std::to_string(candidates_per_second) + "}";
}

std::string serialize_work_request(
    std::optional<std::uint64_t> maximum_assignment_seconds)
{
    if (!maximum_assignment_seconds) {
        return "{}";
    }
    return "{\"maximum_assignment_seconds\":" +
           std::to_string(*maximum_assignment_seconds) + "}";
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
