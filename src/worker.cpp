/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Worker for the CMD05 control plane. It owns a durable anonymous
 * identity, performs a representative benchmark and server-driven backend
 * diagnostics, leases one work unit at a time, reports candidates immediately
 * and submits immutable completion evidence.
 * Network requests are outbound HTTPS (or local HTTP for development) and use
 * bounded response buffers with strict status and response-field checks.
 */
#include <keysearcher/backend_self_test.hpp>
#include <keysearcher/cpu_search.hpp>
#include <keysearcher/fpga_backend.hpp>
#include <keysearcher/search_backend.hpp>
#ifdef KEYSEARCHER_HAVE_CUDA_BACKEND
#include <keysearcher/cuda_backend.hpp>
#endif

#include "executor_config.hpp"
#include "gpu_provider_registry.hpp"
#include "http_retry.hpp"
#include "http_tls.hpp"
#include "node_state.hpp"
#include "platform.hpp"
#include "self_test_report.hpp"
#include "worker_state.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cctype>
#include <filesystem>
#include <future>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t kMaximumResponseBytes = 64U * 1024U;
constexpr std::string_view kWorkerVersion = KEYSEARCHER_VERSION;

struct HttpResponse {
    long status;
    std::string body;
};

std::string uuid_v4()
{
    std::array<unsigned char, 16> bytes{};
    keysearcher::platform::secure_random(bytes.data(), bytes.size());
    bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0FU) | 0x40U);
    bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3FU) | 0x80U);
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        if (index == 4U || index == 6U || index == 8U || index == 10U) {
            output << '-';
        }
        output << std::setw(2) << static_cast<unsigned>(bytes[index]);
    }
    return output.str();
}

std::string base64url_credential()
{
    constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::array<unsigned char, 32> input{};
    keysearcher::platform::secure_random(input.data(), input.size());
    std::string output;
    output.reserve(43);
    std::uint32_t accumulator = 0;
    unsigned bits = 0;
    for (const unsigned char byte : input) {
        accumulator = static_cast<std::uint32_t>((accumulator << 8U) | byte);
        bits += 8U;
        while (bits >= 6U) {
            bits -= 6U;
            output.push_back(alphabet[(accumulator >> bits) & 0x3FU]);
        }
    }
    if (bits != 0U) {
        output.push_back(alphabet[(accumulator << (6U - bits)) & 0x3FU]);
    }
    return output;
}

keysearcher::cmd05::Key random_self_test_key()
{
    /* Pair sums of 255 select the unique maximum-size fibre shape. Four random
     * bytes retain an unpredictable target while guaranteeing that accelerator
     * backends cross their bounded-launch paths during every startup test. */
    std::array<std::uint8_t, 4> random_bytes{};
    keysearcher::platform::secure_random(random_bytes.data(),
                                         random_bytes.size());
    return keysearcher::make_maximum_fibre_challenge(random_bytes);
}

bool looks_like_uuid(std::string_view value)
{
    if (value.size() != 36U) {
        return false;
    }
    for (std::size_t index = 0; index < value.size(); ++index) {
        const bool separator =
            index == 8U || index == 13U || index == 18U || index == 23U;
        if ((separator && value[index] != '-') ||
            (!separator && std::isxdigit(static_cast<unsigned char>(value[index])) == 0)) {
            return false;
        }
    }
    return true;
}

void validate_node_identity(const keysearcher::NodeIdentity& identity)
{
    if (!looks_like_uuid(identity.node_id) || identity.credential.size() != 43U) {
        throw std::runtime_error("shared node state contains an invalid identity");
    }
}

keysearcher::WorkerIdentity load_or_create_identity(
    keysearcher::WorkerState& state, std::string_view backend_kind,
    const std::optional<keysearcher::NodeIdentity>& shared_node = std::nullopt)
{
    const std::optional<keysearcher::WorkerIdentity> existing = state.identity();
    if (existing) {
        const keysearcher::WorkerIdentity& identity = *existing;
        if (!looks_like_uuid(identity.node_id) ||
            !looks_like_uuid(identity.executor_id) ||
            identity.credential.size() != 43U || identity.backend_kind.empty()) {
            throw std::runtime_error("worker state contains an invalid identity");
        }
        if (identity.backend_kind != backend_kind) {
            throw std::runtime_error(
                "worker state belongs to a " + identity.backend_kind +
                " executor, not the selected " + std::string(backend_kind) +
                " backend; use a separate state file for each executor");
        }
        if (shared_node &&
            (identity.node_id != shared_node->node_id ||
             identity.credential != shared_node->credential)) {
            throw std::runtime_error(
                "executor state belongs to a different shared node identity");
        }
        return identity;
    }

    const std::string node_id = shared_node ? shared_node->node_id : uuid_v4();
    const std::string credential =
        shared_node ? shared_node->credential : base64url_credential();
    const keysearcher::WorkerIdentity identity{
        node_id, uuid_v4(), credential, std::string(backend_kind)};
    state.store_identity(identity);
    return identity;
}

std::size_t append_response(char* data, std::size_t item_size, std::size_t count,
                            void* context)
{
    if (item_size != 0U && count > kMaximumResponseBytes / item_size) {
        return 0;
    }
    const std::size_t size = item_size * count;
    auto& body = *static_cast<std::string*>(context);
    if (size > kMaximumResponseBytes - body.size()) {
        return 0;
    }
    body.append(data, size);
    return size;
}

class CurlRuntime {
public:
    CurlRuntime()
    {
        const CURLcode result = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (result != CURLE_OK) {
            throw std::runtime_error(std::string("curl initialization failed: ") +
                                     curl_easy_strerror(result));
        }
        try {
            keysearcher::http_tls::validate_backend();
        } catch (...) {
            curl_global_cleanup();
            throw;
        }
    }

    ~CurlRuntime()
    {
        curl_global_cleanup();
    }

    CurlRuntime(const CurlRuntime&) = delete;
    CurlRuntime& operator=(const CurlRuntime&) = delete;
};

class CurlHandle {
public:
    CurlHandle() : handle_(curl_easy_init())
    {
        if (handle_ == nullptr) {
            throw std::runtime_error("curl_easy_init failed");
        }
    }

    ~CurlHandle()
    {
        curl_easy_cleanup(handle_);
    }

    CURL* get() const
    {
        return handle_;
    }

    CurlHandle(const CurlHandle&) = delete;
    CurlHandle& operator=(const CurlHandle&) = delete;

private:
    CURL* handle_;
};

class HeaderList {
public:
    ~HeaderList()
    {
        curl_slist_free_all(headers_);
    }

    void append(const std::string& value)
    {
        curl_slist* extended = curl_slist_append(headers_, value.c_str());
        if (extended == nullptr) {
            throw std::runtime_error("cannot allocate HTTP request headers");
        }
        headers_ = extended;
    }

    curl_slist* get() const
    {
        return headers_;
    }

    HeaderList(const HeaderList&) = delete;
    HeaderList& operator=(const HeaderList&) = delete;
    HeaderList() = default;

private:
    curl_slist* headers_ = nullptr;
};

class HttpClient {
public:
    HttpClient(std::string server, keysearcher::WorkerIdentity identity,
               keysearcher::WorkerState& state)
        : server_(std::move(server)), identity_(std::move(identity)), state_(state)
    {
        while (!server_.empty() && server_.back() == '/') {
            server_.pop_back();
        }
        const bool secure = server_.rfind("https://", 0) == 0;
        const bool local = has_http_origin("http://127.0.0.1") ||
                           has_http_origin("http://localhost");
        if (!secure && !local) {
            throw std::invalid_argument(
                "server must use HTTPS; plain HTTP is allowed only for localhost");
        }
    }

    HttpResponse post(std::string_view operation, std::string_view path,
                      std::string_view body,
                      bool authenticate = true) const
    {
        return request(operation, path, body, "POST", authenticate);
    }

    HttpResponse put(std::string_view operation, std::string_view path,
                     std::string_view body) const
    {
        return request(operation, path, body, "PUT", true);
    }

    HttpResponse get(std::string_view path) const
    {
        return perform(path, {}, "GET", true, {});
    }

private:
    bool has_http_origin(std::string_view origin) const
    {
        if (server_.rfind(origin, 0) != 0) {
            return false;
        }
        if (server_.size() == origin.size()) {
            return true;
        }
        const char separator = server_[origin.size()];
        return separator == ':' || separator == '/';
    }

    static void configure_common(CURL* handle, std::string& response_body)
    {
        curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, append_response);
        curl_easy_setopt(handle, CURLOPT_WRITEDATA, &response_body);
        curl_easy_setopt(handle, CURLOPT_USERAGENT, "keysearcher/0.2");
        curl_easy_setopt(handle, CURLOPT_TIMEOUT, 30L);
        curl_easy_setopt(handle, CURLOPT_CONNECTTIMEOUT, 10L);
        curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
        /* Keep libcurl's certificate and hostname checks explicit. Windows
         * release builds use Schannel and therefore the native certificate
         * store; no private CA bundle or insecure fallback is installed. */
        curl_easy_setopt(handle, CURLOPT_SSL_VERIFYPEER, 1L);
        curl_easy_setopt(handle, CURLOPT_SSL_VERIFYHOST, 2L);
    }

    HttpResponse request(std::string_view operation, std::string_view path,
                         std::string_view body, const char* method,
                         bool authenticate) const
    {
        const std::string key = state_.idempotency_key(
            operation, method, path, body, uuid_v4());
        const HttpResponse response =
            perform(path, body, method, authenticate, key);
        if (!keysearcher::http_retry::is_transient_status(response.status)) {
            state_.complete_operation(operation);
        }
        return response;
    }

    HttpResponse perform(std::string_view path, std::string_view body,
                         const char* method, bool authenticate,
                         std::string_view idempotency_key) const
    {
        const std::string url = server_ + std::string(path);
        for (unsigned attempt = 1U;
             attempt <= keysearcher::http_retry::kMaximumAttempts; ++attempt) {
            // A fresh handle and response buffer prevent partial state from a
            // failed transfer leaking into the next attempt.
            CurlHandle handle;
            CURL* native_handle = handle.get();
            HeaderList headers;
            std::string response_body;
            const bool idempotent_write = !idempotency_key.empty();
            if (idempotent_write) {
                headers.append("Content-Type: application/json");
                headers.append("Idempotency-Key: " +
                               std::string(idempotency_key));
            }
            if (authenticate) {
                headers.append("Authorization: Bearer " + identity_.credential);
            }
            curl_easy_setopt(native_handle, CURLOPT_URL, url.c_str());
            curl_easy_setopt(native_handle, CURLOPT_HTTPHEADER, headers.get());
            if (idempotent_write) {
                curl_easy_setopt(native_handle, CURLOPT_CUSTOMREQUEST, method);
                curl_easy_setopt(native_handle, CURLOPT_POSTFIELDS, body.data());
                curl_easy_setopt(native_handle, CURLOPT_POSTFIELDSIZE_LARGE,
                                 static_cast<curl_off_t>(body.size()));
            }
            configure_common(native_handle, response_body);

            const CURLcode result = curl_easy_perform(native_handle);
            long status = 0;
            curl_off_t retry_after_seconds = 0;
            if (result == CURLE_OK) {
                const CURLcode status_result = curl_easy_getinfo(
                    native_handle, CURLINFO_RESPONSE_CODE, &status);
                if (status_result != CURLE_OK) {
                    throw std::runtime_error(
                        "cannot read HTTP response status from libcurl");
                }
                static_cast<void>(curl_easy_getinfo(
                    native_handle, CURLINFO_RETRY_AFTER, &retry_after_seconds));
            }

            const keysearcher::http_retry::Action action =
                keysearcher::http_retry::action(attempt, result, status);
            if (action == keysearcher::http_retry::Action::return_response) {
                return {status, std::move(response_body)};
            }
            if (action == keysearcher::http_retry::Action::fail_transport) {
                throw std::runtime_error(
                    std::string("HTTP ") + method + " failed after " +
                    std::to_string(attempt) + " attempt" +
                    (attempt == 1U ? "" : "s") + ": " +
                    curl_easy_strerror(result));
            }

            const std::chrono::seconds retry_delay =
                keysearcher::http_retry::delay(attempt, retry_after_seconds);
            std::cerr << "HTTP " << method << " transient ";
            if (result == CURLE_OK) {
                std::cerr << "response " << status;
            } else {
                std::cerr << "transport failure " << static_cast<int>(result);
            }
            std::cerr << " on attempt " << attempt << "/"
                      << keysearcher::http_retry::kMaximumAttempts
                      << "; retrying in " << retry_delay.count() << "s.\n";
            std::this_thread::sleep_for(retry_delay);
        }
        throw std::logic_error("HTTP retry loop exceeded its attempt limit");
    }

    std::string server_;
    keysearcher::WorkerIdentity identity_;
    keysearcher::WorkerState& state_;
};

std::size_t json_value_position(const std::string& json, std::string_view field)
{
    const std::string marker = "\"" + std::string(field) + "\"";
    const std::size_t name = json.find(marker);
    if (name == std::string::npos) {
        throw std::runtime_error("server response omits field: " + std::string(field));
    }
    const std::size_t colon = json.find(':', name + marker.size());
    if (colon == std::string::npos) {
        throw std::runtime_error("server response has malformed field: " +
                                 std::string(field));
    }
    const std::size_t value = json.find_first_not_of(" \t\r\n", colon + 1U);
    if (value == std::string::npos) {
        throw std::runtime_error("server response has empty field: " +
                                 std::string(field));
    }
    return value;
}

bool json_has_field(const std::string& json, std::string_view field)
{
    return json.find("\"" + std::string(field) + "\"") != std::string::npos;
}

std::string json_string(const std::string& json, std::string_view field)
{
    const std::size_t value = json_value_position(json, field);
    if (json[value] != '"') {
        throw std::runtime_error("server response field is not a string: " +
                                 std::string(field));
    }
    const std::size_t end = json.find('"', value + 1U);
    if (end == std::string::npos || json.find('\\', value + 1U) < end) {
        throw std::runtime_error("server response string requires unsupported escaping");
    }
    return json.substr(value + 1U, end - value - 1U);
}

std::uint64_t json_unsigned(const std::string& json, std::string_view field)
{
    std::size_t position = json_value_position(json, field);
    if (json[position] < '0' || json[position] > '9') {
        throw std::runtime_error("server response field is not unsigned: " +
                                 std::string(field));
    }
    std::uint64_t result = 0;
    while (position < json.size() && json[position] >= '0' && json[position] <= '9') {
        const unsigned digit = static_cast<unsigned>(json[position] - '0');
        if (result > (std::numeric_limits<std::uint64_t>::max() - digit) / 10U) {
            throw std::runtime_error("server response integer overflow");
        }
        result = result * 10U + digit;
        ++position;
    }
    return result;
}

bool json_boolean(const std::string& json, std::string_view field)
{
    const std::size_t value = json_value_position(json, field);
    if (json.compare(value, 4U, "true") == 0) {
        return true;
    }
    if (json.compare(value, 5U, "false") == 0) {
        return false;
    }
    throw std::runtime_error("server response field is not Boolean: " +
                             std::string(field));
}

unsigned hex_digit(char value)
{
    if (value >= '0' && value <= '9') {
        return static_cast<unsigned>(value - '0');
    }
    if (value >= 'a' && value <= 'f') {
        return static_cast<unsigned>(value - 'a' + 10);
    }
    throw std::runtime_error("server target contains non-lowercase hexadecimal");
}

keysearcher::cmd05::Output parse_target(const std::string& text)
{
    if (text.size() != 16U) {
        throw std::runtime_error("server target is not eight bytes");
    }
    keysearcher::cmd05::Output output{};
    for (std::size_t index = 0; index < output.size(); ++index) {
        output[index] = static_cast<std::uint8_t>(
            (hex_digit(text[index * 2U]) << 4U) | hex_digit(text[index * 2U + 1U]));
    }
    return output;
}

std::string hex_key(const keysearcher::cmd05::Key& key)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const std::uint8_t byte : key) {
        output << std::setw(2) << static_cast<unsigned>(byte);
    }
    return output.str();
}

void require_status(const HttpResponse& response, long first, long second = -1)
{
    if (response.status != first && response.status != second) {
        throw std::runtime_error("server returned HTTP " +
                                 std::to_string(response.status) + ": " +
                                 response.body);
    }
}

class Worker {
public:
    Worker(std::string server, keysearcher::WorkerIdentity identity,
           keysearcher::WorkerState& state, const keysearcher::SearchBackend& backend)
        : identity_(std::move(identity)), http_(std::move(server), identity_, state),
          state_(state), backend_(backend)
    {
    }

    void register_worker()
    {
        const std::string registration = "{\"node_id\":\"" + identity_.node_id +
                                         "\",\"credential\":\"" +
                                         identity_.credential + "\"}";
        require_status(http_.post("register-node", "/api/worker/v1/nodes",
                                  registration, false),
                       200, 201);
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        require_status(http_.put("register-executor", executor_path,
                                 "{\"backend_kind\":\"" +
                                     std::string(backend_.kind()) + "\","
                                 "\"worker_version\":\"" +
                                     std::string(kWorkerVersion) + "\","
                                 "\"backend_version\":\"" +
                                     std::string(backend_.backend_version()) + "\","
                                 "\"configuration_fingerprint\":\"" +
                                     std::string(backend_.configuration_fingerprint()) +
                                     "\"}"),
                       200, 201);
    }

    bool run_once(std::optional<std::uint64_t> measured_rate = std::nullopt)
    {
        const std::uint64_t rate = measured_rate ? *measured_rate
                                                 : backend_.benchmark();
        std::cout << "Benchmarked " << backend_.kind() << " backend at " << rate
                  << " candidates/s.\n";
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        require_status(http_.post("benchmark:" + std::to_string(rate),
                                  executor_path + "/benchmark",
                                  "{\"candidates_per_second\":" +
                                      std::to_string(rate) + "}"),
                       200);

        std::optional<keysearcher::StoredAssignment> assignment =
            recover_assignment();
        if (!assignment) {
            assignment = request_assignment(executor_path);
        }
        if (!assignment) {
            std::cout << "No work is currently available.\n";
            return false;
        }
        validate_assignment(*assignment);

        current_assignment_ = &*assignment;
        resume_groups_ = assignment->groups_completed;
        resume_candidates_ = assignment->candidates_tested;
        active_candidates_found_ = assignment->candidates_found;
        next_heartbeat_ = std::chrono::steady_clock::now();
        const auto start = std::chrono::steady_clock::now();
        const keysearcher::SearchResult result = backend_.search(
            assignment->first_group + resume_groups_, assignment->end_group,
            assignment->target,
            std::bind(&Worker::report_candidate, this, std::placeholders::_1),
            std::bind(&Worker::report_progress, this, std::placeholders::_1));
        const auto elapsed = std::chrono::steady_clock::now() - start;
        current_assignment_ = nullptr;

        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    elapsed)
                                    .count();
        const std::uint64_t total_candidates = resume_candidates_ +
                                               result.candidates_tested;
        if (total_candidates != assignment->candidate_count) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend did not search the complete work unit");
        }
        const std::string outcome = active_candidates_found_ == 0U
                                        ? "not_found"
                                        : "candidate_reported";
        const std::uint64_t reported_elapsed =
            elapsed_ms == 0 ? 1U : static_cast<std::uint64_t>(elapsed_ms);
        const std::string completion =
            "{\"outcome\":\"" + outcome + "\",\"candidates_tested\":" +
            std::to_string(total_candidates) + ",\"elapsed_ms\":" +
            std::to_string(reported_elapsed) + "}";
        require_status(http_.post(
                           "completion:" + assignment->assignment_id + ":" +
                               std::to_string(reported_elapsed),
                           assignment_path(*assignment) + "/completion", completion),
                       200, 201);
        state_.clear_assignment();
        std::cout << "Completed " << total_candidates << " candidates and found "
                  << active_candidates_found_ << ".\n";
        return true;
    }

private:
    std::string assignment_path(
        const keysearcher::StoredAssignment& assignment) const
    {
        return "/api/worker/v1/nodes/" + identity_.node_id + "/assignments/" +
               assignment.assignment_id;
    }

    std::optional<keysearcher::StoredAssignment> recover_assignment()
    {
        std::optional<keysearcher::StoredAssignment> assignment = state_.assignment();
        if (!assignment) {
            return std::nullopt;
        }
        const HttpResponse response = http_.get(assignment_path(*assignment));
        require_status(response, 200);
        const std::string remote_state = json_string(response.body, "state");
        if (remote_state == "completed" || remote_state == "cancelled") {
            state_.clear_assignment();
            return std::nullopt;
        }
        if (remote_state != "leased" && remote_state != "expired") {
            throw std::runtime_error("server returned unsupported assignment state: " +
                                     remote_state);
        }
        std::cout << "Resuming assignment " << assignment->assignment_id << " after "
                  << assignment->groups_completed << " completed fibre groups.\n";
        return assignment;
    }

    std::optional<keysearcher::StoredAssignment> request_assignment(
        const std::string& executor_path)
    {
        for (;;) {
            const HttpResponse work = http_.post(
                "request-work", executor_path + "/work", "{}");
            require_status(work, 200, 201);
            if (work.status == 200) {
                return std::nullopt;
            }
            if (json_has_field(work.body, "diagnostic_id")) {
                run_diagnostic(executor_path, work.body);
                continue;
            }
            keysearcher::StoredAssignment assignment{
                json_string(work.body, "assignment_id"),
                json_string(work.body, "work_unit_id"),
                json_unsigned(work.body, "first_group"),
                json_unsigned(work.body, "end_group"),
                json_unsigned(work.body, "candidate_count"),
                json_unsigned(work.body, "heartbeat_interval_seconds"),
                parse_target(json_string(work.body, "target")),
            };
            validate_assignment(assignment);
            state_.store_assignment(assignment);
            return assignment;
        }
    }

    void run_diagnostic(const std::string& executor_path,
                        const std::string& response)
    {
        const std::string diagnostic_id = json_string(response, "diagnostic_id");
        const std::uint64_t generation =
            json_unsigned(response, "configuration_generation");
        const std::uint64_t first_group = json_unsigned(response, "first_group");
        const std::uint64_t end_group = json_unsigned(response, "end_group");
        const std::uint64_t candidate_count =
            json_unsigned(response, "candidate_count");
        const keysearcher::cmd05::Output target =
            parse_target(json_string(response, "target"));
        if (first_group >= end_group ||
            keysearcher::cmd05::candidate_count(first_group, end_group) !=
                candidate_count) {
            throw std::runtime_error("server diagnostic is internally inconsistent");
        }

        std::optional<keysearcher::cmd05::Key> candidate;
        const keysearcher::SearchResult result = backend_.search(
            first_group, end_group, target,
            [&candidate](const keysearcher::cmd05::Key& found) {
                if (!candidate) {
                    candidate = found;
                }
            });
        if (result.candidates_tested != candidate_count) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend did not complete its diagnostic");
        }

        std::string evidence = "{\"configuration_generation\":" +
                               std::to_string(generation);
        if (candidate) {
            evidence += ",\"outcome\":\"candidate_reported\",\"candidate\":\"" +
                        hex_key(*candidate) + "\"}";
        } else {
            evidence += ",\"outcome\":\"not_found\"}";
        }
        const HttpResponse completion = http_.post(
            "diagnostic:" + diagnostic_id + ":" + std::to_string(generation),
            executor_path + "/diagnostics/" + diagnostic_id, evidence);
        require_status(completion, 200, 201);
        if (!json_boolean(completion.body, "passed")) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend failed diagnostic " + diagnostic_id);
        }
        std::cout << "Passed backend diagnostic " << diagnostic_id << ".\n";
    }

    static void validate_assignment(
        const keysearcher::StoredAssignment& assignment)
    {
        if (assignment.first_group >= assignment.end_group) {
            throw std::runtime_error("stored assignment has an empty group range");
        }
        const std::uint64_t group_count = assignment.end_group -
                                          assignment.first_group;
        if (assignment.groups_completed > group_count ||
            keysearcher::cmd05::candidate_count(assignment.first_group,
                                                assignment.end_group) !=
                assignment.candidate_count ||
            keysearcher::cmd05::candidate_count(
                assignment.first_group,
                assignment.first_group + assignment.groups_completed) !=
                assignment.candidates_tested) {
            throw std::runtime_error("stored assignment is internally inconsistent");
        }
    }

    void report_candidate(const keysearcher::cmd05::Key& key)
    {
        const std::string candidate = hex_key(key);
        const HttpResponse response = http_.post(
            "candidate:" + current_assignment_->assignment_id + ":" + candidate,
            assignment_path(*current_assignment_) + "/candidates",
            "{\"candidate\":\"" + candidate + "\"}");
        // A crash after the server response but before the fibre checkpoint can
        // rediscover the same key. The server returns 200 for that deduplicated
        // evidence and 201 for the first report; both are successful.
        require_status(response, 200, 201);
        ++active_candidates_found_;
        std::cout << "Reported candidate " << candidate << ".\n";
    }

    void report_progress(std::uint64_t newly_completed_groups)
    {
        const std::uint64_t total_groups = resume_groups_ + newly_completed_groups;
        const std::uint64_t newly_tested = keysearcher::cmd05::candidate_count(
            current_assignment_->first_group + resume_groups_,
            current_assignment_->first_group + total_groups);
        state_.checkpoint(total_groups, resume_candidates_ + newly_tested,
                          active_candidates_found_);

        const auto now = std::chrono::steady_clock::now();
        if (now < next_heartbeat_) {
            return;
        }
        const std::string body = "{\"groups_completed\":" +
                                 std::to_string(total_groups) + "}";
        require_status(http_.post(
                           "heartbeat:" + current_assignment_->assignment_id + ":" +
                               std::to_string(total_groups),
                           assignment_path(*current_assignment_) + "/heartbeat", body),
                       200);
        next_heartbeat_ = now + std::chrono::seconds(
                                    current_assignment_->heartbeat_interval_seconds);
    }

    keysearcher::WorkerIdentity identity_;
    HttpClient http_;
    keysearcher::WorkerState& state_;
    const keysearcher::SearchBackend& backend_;
    const keysearcher::StoredAssignment* current_assignment_ = nullptr;
    std::uint64_t resume_groups_ = 0;
    std::uint64_t resume_candidates_ = 0;
    std::uint64_t active_candidates_found_ = 0;
    std::chrono::steady_clock::time_point next_heartbeat_{};
};

enum class GpuOptionMode {
    unspecified,
    enabled,
    disabled,
};

enum class OfflineTestMode {
    none,
    human,
    json,
    conformance_json,
};

struct Options {
    std::string server;
    std::filesystem::path state_path;
    std::filesystem::path state_directory;
    std::vector<keysearcher::BackendKind> backends{
        keysearcher::BackendKind::cpu};
    keysearcher::ExecutorSelection executor_selection;
    unsigned cpu_threads = 1U;
    bool cpu_idle_priority = false;
    bool cpu_options_set = false;
    bool backend_option_set = false;
    GpuOptionMode gpu_option_mode = GpuOptionMode::unspecified;
    bool list_devices = false;
    OfflineTestMode offline_test = OfflineTestMode::none;
    std::string qualification_backend;
    std::optional<keysearcher::CpuImplementation>
        qualification_cpu_implementation;
    bool register_only = false;
};

void configure_qualification_selection(Options& options)
{
    if (options.backend_option_set) {
        throw std::invalid_argument(
            "--qualification-backend cannot be combined with --backend");
    }
    options.executor_selection.enable_cpu =
        options.qualification_backend == "cpu";
    options.executor_selection.enable_gpus =
        options.qualification_backend == "cuda" ||
        options.qualification_backend == "hip" ||
        options.qualification_backend == "sycl";
    options.executor_selection.enable_fpgas =
        options.qualification_backend == "fpga";
    options.executor_selection.require_cpu =
        options.executor_selection.enable_cpu;
    options.executor_selection.require_gpu =
        options.executor_selection.enable_gpus;
    if (options.executor_selection.enable_gpus) {
        options.executor_selection.gpu_provider_names = {
            options.qualification_backend};
    }
    if (options.executor_selection.enable_fpgas &&
        options.executor_selection.fpgas.empty()) {
        throw std::invalid_argument(
            "FPGA qualification requires at least one --fpga configuration");
    }
    if (!options.executor_selection.enable_fpgas &&
        !options.executor_selection.fpgas.empty()) {
        throw std::invalid_argument(
            "--fpga is valid only for FPGA qualification");
    }
    if (!options.executor_selection.enable_gpus &&
        options.gpu_option_mode == GpuOptionMode::enabled) {
        throw std::invalid_argument(
            "GPU selection options require CUDA, HIP or SYCL qualification");
    }
    if (options.executor_selection.enable_gpus &&
        options.gpu_option_mode == GpuOptionMode::disabled) {
        throw std::invalid_argument(
            "--no-gpus cannot be used for GPU qualification");
    }
    if (options.executor_selection.enable_cpu &&
        !options.qualification_cpu_implementation) {
        throw std::invalid_argument(
            "CPU qualification requires --qualification-cpu-implementation");
    }
    if (!options.executor_selection.enable_cpu &&
        options.qualification_cpu_implementation) {
        throw std::invalid_argument(
            "--qualification-cpu-implementation requires CPU qualification");
    }
}

void select_offline_test(Options& options, OfflineTestMode mode,
                         std::string_view option)
{
    if (options.offline_test != OfflineTestMode::none) {
        throw std::invalid_argument(
            "offline test modes cannot be combined: " + std::string(option));
    }
    options.offline_test = mode;
}

unsigned parse_cpu_thread_count(std::string_view value)
{
    unsigned count = 0;
    const std::from_chars_result parsed =
        std::from_chars(value.data(), value.data() + value.size(), count);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        count == 0U || count > keysearcher::kMaximumCpuThreads) {
        throw std::invalid_argument(
            "--cpu-threads must be an integer between 1 and 256");
    }
    return count;
}

std::uint64_t parse_cpu_minimum_rate(std::string_view value)
{
    std::uint64_t rate = 0U;
    const std::from_chars_result parsed =
        std::from_chars(value.data(), value.data() + value.size(), rate);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size()) {
        throw std::invalid_argument(
            "--cpu-min-rate must be a non-negative integer");
    }
    return rate;
}

Options parse_options(int argc, char** argv)
{
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if ((argument == "--server" || argument == "--state" ||
             argument == "--state-dir" || argument == "--gpus" ||
             argument == "--gpu" || argument == "--fpga" ||
             argument == "--backend" || argument == "--cpu-threads" ||
             argument == "--cpu-priority" || argument == "--cpu-min-rate" ||
             argument == "--qualification-backend" ||
             argument == "--qualification-cpu-implementation") &&
            index + 1 < argc) {
            const std::string value = argv[++index];
            if (argument == "--server") {
                options.server = value;
            } else if (argument == "--state") {
                options.state_path = value;
            } else if (argument == "--state-dir") {
                options.state_directory = value;
            } else if (argument == "--backend") {
                options.backends = keysearcher::parse_backend_selection(value);
                options.backend_option_set = true;
            } else if (argument == "--qualification-backend") {
                if (value != "cpu" && value != "cuda" && value != "hip" &&
                    value != "sycl" && value != "fpga") {
                    throw std::invalid_argument(
                        "--qualification-backend accepts cpu, cuda, hip, sycl or fpga");
                }
                options.qualification_backend = value;
            } else if (argument == "--qualification-cpu-implementation") {
                if (value == "sse2") {
                    options.qualification_cpu_implementation =
                        keysearcher::CpuImplementation::sse2;
                } else if (value == "avx2") {
                    options.qualification_cpu_implementation =
                        keysearcher::CpuImplementation::avx2;
                } else {
                    throw std::invalid_argument(
                        "--qualification-cpu-implementation accepts sse2 or avx2");
                }
            } else if (argument == "--gpus") {
                if (value != "auto") {
                    throw std::invalid_argument("--gpus accepts only auto");
                }
                if (options.gpu_option_mode == GpuOptionMode::disabled) {
                    throw std::invalid_argument(
                        "--gpus cannot be combined with --no-gpus");
                }
                options.executor_selection.enable_gpus = true;
                options.gpu_option_mode = GpuOptionMode::enabled;
            } else if (argument == "--gpu") {
                if (options.gpu_option_mode == GpuOptionMode::disabled) {
                    throw std::invalid_argument(
                        "--gpu cannot be combined with --no-gpus");
                }
                options.executor_selection.gpu_ids.push_back(value);
                options.executor_selection.enable_gpus = true;
                options.executor_selection.require_gpu = true;
                options.gpu_option_mode = GpuOptionMode::enabled;
            } else if (argument == "--fpga") {
                options.executor_selection.fpgas.push_back(
                    keysearcher::parse_fpga_configuration(value));
            } else if (argument == "--cpu-threads") {
                options.cpu_threads = parse_cpu_thread_count(value);
                options.cpu_options_set = true;
            } else if (argument == "--cpu-min-rate") {
                options.executor_selection.minimum_cpu_rate =
                    parse_cpu_minimum_rate(value);
                options.cpu_options_set = true;
            } else {
                if (value != "normal" && value != "idle") {
                    throw std::invalid_argument(
                        "--cpu-priority must be normal or idle");
                }
                options.cpu_idle_priority = value == "idle";
                options.cpu_options_set = true;
            }
        } else if (argument == "--register-only") {
            options.register_only = true;
        } else if (argument == "--no-gpus") {
            if (options.gpu_option_mode == GpuOptionMode::enabled) {
                throw std::invalid_argument(
                    "--no-gpus cannot be combined with GPU selection options");
            }
            options.executor_selection.enable_gpus = false;
            options.gpu_option_mode = GpuOptionMode::disabled;
        } else if (argument == "--require-gpu") {
            if (options.gpu_option_mode == GpuOptionMode::disabled) {
                throw std::invalid_argument(
                    "--require-gpu cannot be combined with --no-gpus");
            }
            options.executor_selection.require_gpu = true;
            options.gpu_option_mode = GpuOptionMode::enabled;
        } else if (argument == "--list-devices") {
            options.list_devices = true;
        } else if (argument == "--self-test") {
            select_offline_test(options, OfflineTestMode::human, argument);
        } else if (argument == "--self-test-json") {
            select_offline_test(options, OfflineTestMode::json, argument);
        } else if (argument == "--qualification-test-json") {
            select_offline_test(
                options, OfflineTestMode::conformance_json, argument);
        } else {
            throw std::invalid_argument("unknown or incomplete argument: " + argument);
        }
    }
    const bool has_state_file = !options.state_path.empty();
    const bool has_state_directory = !options.state_directory.empty();
    if (!options.list_devices && options.offline_test == OfflineTestMode::none &&
        (options.server.empty() || has_state_file == has_state_directory)) {
        throw std::invalid_argument(
            "usage: keysearcher_worker --server URL "
            "(--state FILE | --state-dir DIRECTORY) "
            "[--backend cpu|cuda|fpga|LIST] [--cpu-threads N] "
            "[--cpu-priority normal|idle] [--cpu-min-rate N] "
            "[--gpus auto | --no-gpus] "
            "[--gpu DEVICE-ID] [--require-gpu] "
            "[--fpga NAME=uart:/absolute/device/path] [--list-devices] "
            "[--self-test | --self-test-json | --qualification-test-json] "
            "[--qualification-backend KIND] "
            "[--qualification-cpu-implementation sse2|avx2] "
            "[--register-only]");
    }
    if (options.offline_test != OfflineTestMode::none &&
        (!options.server.empty() || has_state_file || has_state_directory ||
         options.register_only || options.list_devices)) {
        throw std::invalid_argument(
            "--self-test is an offline mode and cannot be combined with "
            "--server, --state, --state-dir, --register-only or --list-devices");
    }
    if (options.offline_test == OfflineTestMode::conformance_json &&
        options.qualification_backend.empty()) {
        throw std::invalid_argument(
            "--qualification-test-json requires --qualification-backend");
    }
    if (options.offline_test != OfflineTestMode::conformance_json &&
        !options.qualification_backend.empty()) {
        throw std::invalid_argument(
            "--qualification-backend requires --qualification-test-json");
    }
    if (has_state_file && keysearcher::platform::requires_private_state_directory()) {
        throw std::invalid_argument(
            "this platform requires --state-dir so SQLite sidecars inherit "
            "private access controls");
    }
    if (options.backend_option_set &&
        options.gpu_option_mode != GpuOptionMode::unspecified) {
        throw std::invalid_argument(
            "--backend cannot be combined with GPU discovery options");
    }
    if (options.offline_test == OfflineTestMode::conformance_json) {
        configure_qualification_selection(options);
    }
    if (options.backend_option_set) {
        const bool has_cpu =
            std::find(options.backends.begin(), options.backends.end(),
                      keysearcher::BackendKind::cpu) != options.backends.end();
        const bool has_cuda =
            std::find(options.backends.begin(), options.backends.end(),
                      keysearcher::BackendKind::gpu) != options.backends.end();
        const bool has_fpga =
            std::find(options.backends.begin(), options.backends.end(),
                      keysearcher::BackendKind::fpga) != options.backends.end();
        options.executor_selection.enable_cpu = has_cpu;
        options.executor_selection.require_cpu = has_cpu;
        options.executor_selection.enable_gpus = has_cuda;
        options.executor_selection.enable_fpgas = has_fpga;
        options.executor_selection.require_gpu = has_cuda;
        if (has_cuda) {
            options.executor_selection.gpu_provider_names.push_back("cuda");
        }
        if (has_fpga && options.executor_selection.fpgas.empty()) {
            throw std::invalid_argument(
                "--backend fpga requires at least one --fpga configuration");
        }
        if (!has_fpga && !options.executor_selection.fpgas.empty()) {
            throw std::invalid_argument(
                "--fpga was configured but the backend list excludes fpga");
        }
    } else if (has_state_file &&
               options.gpu_option_mode == GpuOptionMode::unspecified) {
        // Preserve the original single-file default as CPU-only. Automatic
        // multi-device discovery requires the independently recoverable state
        // files provided by --state-dir.
        options.executor_selection.enable_gpus = false;
        options.executor_selection.require_cpu = true;
    }
    if (!options.executor_selection.enable_cpu && options.cpu_options_set) {
        throw std::invalid_argument(
            "CPU configuration options require the CPU backend");
    }
    if (options.executor_selection.enable_cpu && options.cpu_options_set) {
        options.executor_selection.require_cpu = true;
    }
    return options;
}

keysearcher::GpuProviderRegistry discover_gpu_providers()
{
    std::vector<keysearcher::BuiltinGpuProvider> builtin_providers;
#ifdef KEYSEARCHER_HAVE_CUDA_BACKEND
    builtin_providers.push_back(keysearcher::BuiltinGpuProvider{
        "cuda",
        keysearcher::GpuProviderInstance{
            keysearcher::builtin_cuda_provider(), {}},
    });
#endif
#ifdef KEYSEARCHER_HAVE_DYNAMIC_GPU_PROVIDERS
    return keysearcher::GpuProviderRegistry::discover_installed_allowlisted(
        std::move(builtin_providers));
#else
    return keysearcher::GpuProviderRegistry::from_builtin(
        std::move(builtin_providers));
#endif
}

std::unique_ptr<keysearcher::SearchBackend> make_backend(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::GpuProviderRegistry& gpu_providers,
    std::optional<keysearcher::CpuImplementation> cpu_implementation =
        std::nullopt)
{
    if (executor.backend_kind == keysearcher::BackendKind::cpu) {
        if (cpu_implementation) {
            return keysearcher::make_cpu_backend_for_qualification(
                executor.cpu_threads, *cpu_implementation);
        }
        return keysearcher::make_cpu_backend(executor.cpu_threads);
    }
#ifdef KEYSEARCHER_HAVE_FPGA_BACKEND
    if (executor.backend_kind == keysearcher::BackendKind::fpga) {
        if (!executor.fpga || executor.fpga->transport != "uart") {
            throw std::runtime_error("FPGA executor has no UART configuration");
        }
        return keysearcher::make_fpga_uart_backend(
            executor.fpga->name, executor.fpga->endpoint);
    }
#endif
    if (executor.backend_kind == keysearcher::BackendKind::gpu) {
        if (!executor.gpu_device) {
            throw std::runtime_error("GPU executor has no selected device");
        }
        return gpu_providers.make_backend(*executor.gpu_device);
    }
    throw std::runtime_error("selected backend is not present in this worker build");
}

struct ExecutorPresentation {
    std::string stable_id;
    std::string display_name;
};

ExecutorPresentation describe_executor(
    const keysearcher::ExecutorSpec& executor,
    const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus)
{
    if (executor.backend_kind == keysearcher::BackendKind::cpu) {
        return ExecutorPresentation{"cpu", "Host CPU"};
    }
    if (executor.backend_kind == keysearcher::BackendKind::fpga) {
        if (!executor.fpga) {
            throw std::runtime_error("FPGA executor has no device description");
        }
        return ExecutorPresentation{
            executor.instance_name,
            executor.fpga->transport + ':' + executor.fpga->endpoint};
    }
    if (!executor.gpu_device) {
        throw std::runtime_error("GPU executor has no selected device");
    }
    for (const keysearcher::DiscoveredGpu& device : discovered_gpus) {
        if (device.reference == *executor.gpu_device) {
            return ExecutorPresentation{device.stable_id, device.display_name};
        }
    }
    throw std::runtime_error("selected GPU is absent from discovery results");
}

std::string self_test_summary(
    std::string_view stable_id, std::string_view display_name,
    const keysearcher::SearchBackend& backend,
    const keysearcher::BackendSelfTestReport& report)
{
    const keysearcher::BackendSelfTestVectorReport& positive = report.positive;
    const keysearcher::BackendSelfTestVectorReport& negative = report.negative;
    std::ostringstream output;
    output << "PASS"
           << "\tstable_id=" << stable_id
           << "\tdisplay_name=" << display_name
           << "\tbackend_kind=" << backend.kind()
           << "\tbackend_version=" << backend.backend_version()
           << "\tfingerprint=" << backend.configuration_fingerprint()
           << "\tpositive_tested=" << positive.candidates_tested
           << "\tpositive_found=" << positive.candidates_found
           << "\tnegative_tested=" << negative.candidates_tested
           << "\tnegative_found=" << negative.candidates_found;
    return output.str();
}

std::string randomized_self_test_summary(
    const keysearcher::BackendSelfTestReport& report)
{
    std::ostringstream output;
    output << "\trandom_positive_tested=" << report.positive.candidates_tested
           << "\trandom_positive_found=" << report.positive.candidates_found
           << "\trandom_negative_tested=" << report.negative.candidates_tested
           << "\trandom_negative_found=" << report.negative.candidates_found;
    return output.str();
}

std::string fpga_telemetry_status(std::uint8_t status)
{
    std::vector<std::string_view> names;
    if ((status & keysearcher::kFpgaTelemetrySampleValid) != 0U) {
        names.push_back("valid");
    }
    if ((status & keysearcher::kFpgaTelemetryJtagBusy) != 0U) {
        names.push_back("jtag-busy");
    }
    if ((status & keysearcher::kFpgaTelemetryJtagLocked) != 0U) {
        names.push_back("jtag-locked");
    }
    if ((status & keysearcher::kFpgaTelemetryJtagModified) != 0U) {
        names.push_back("jtag-modified");
    }
    if ((status & keysearcher::kFpgaTelemetryDrpTimeout) != 0U) {
        names.push_back("drp-timeout");
    }
    std::ostringstream output;
    for (std::size_t index = 0U; index < names.size(); ++index) {
        if (index != 0U) {
            output << ',';
        }
        output << names[index];
    }
    const std::uint8_t unknown = static_cast<std::uint8_t>(
        status & ~keysearcher::kFpgaTelemetryKnownStatus);
    if (unknown != 0U) {
        if (!names.empty()) {
            output << ',';
        }
        output << "unknown-0x" << std::hex << static_cast<unsigned>(unknown);
    }
    const std::string description = output.str();
    return description.empty() ? "not-yet-sampled" : description;
}

void report_fpga_telemetry(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::SearchBackend& backend)
{
    if (executor.backend_kind != keysearcher::BackendKind::fpga) {
        return;
    }
    const auto* fpga = dynamic_cast<const keysearcher::FpgaBackend*>(&backend);
    if (fpga == nullptr) {
        std::cerr << "keysearcher_worker (" << executor.instance_name
                  << "): FPGA backend does not expose its telemetry interface\n";
        return;
    }
    try {
        const std::optional<keysearcher::FpgaTelemetry> telemetry =
            fpga->telemetry();
        if (!telemetry) {
            return;
        }
        std::ostringstream output;
        output << "FPGA_TELEMETRY"
               << "\tname=" << executor.instance_name
               << "\tstatus=0x" << std::hex << std::setfill('0')
               << std::setw(2) << static_cast<unsigned>(telemetry->status)
               << "\tstatus_names=" << fpga_telemetry_status(telemetry->status)
               << std::dec << "\tsample=" << telemetry->sample_counter
               << "\ttemperature_raw=0x" << std::hex << std::setw(4)
               << telemetry->temperature_raw
               << "\tvccint_raw=0x" << std::setw(4) << telemetry->vccint_raw
               << "\tvccaux_raw=0x" << std::setw(4) << telemetry->vccaux_raw
               << std::dec << std::fixed << std::setprecision(2)
               << "\ttemperature_c=" << telemetry->temperature_celsius
               << std::setprecision(3)
               << "\tvccint_v=" << telemetry->vccint_volts
               << "\tvccaux_v=" << telemetry->vccaux_volts;
        std::cout << output.str() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "keysearcher_worker (" << executor.instance_name
                  << "): FPGA telemetry unavailable: " << error.what() << '\n';
    }
}

std::optional<keysearcher::BackendSelfTestReport> qualify_gpu_backend(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::SearchBackend& backend)
{
    if (executor.backend_kind != keysearcher::BackendKind::gpu) {
        return std::nullopt;
    }
    return keysearcher::run_backend_randomized_self_test(
        backend, random_self_test_key());
}

keysearcher::OfflineSelfTestExecutorReport failed_self_test_report(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::SearchBackend* backend)
{
    if (backend != nullptr) {
        return keysearcher::OfflineSelfTestExecutorReport{
            std::string(backend->kind()),
            std::string(backend->backend_version()),
            std::string(backend->configuration_fingerprint()), std::nullopt,
            std::nullopt, std::nullopt,
            "backend self-test failed; see standard error"};
    }
    return keysearcher::OfflineSelfTestExecutorReport{
        std::string(keysearcher::backend_kind_name(executor.backend_kind)),
        "unavailable", "unavailable", std::nullopt, std::nullopt,
        std::nullopt, "backend self-test failed; see standard error"};
}

bool run_offline_self_tests(
    const std::vector<keysearcher::ExecutorSpec>& executors,
    const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus,
    const keysearcher::GpuProviderRegistry& gpu_providers,
    OfflineTestMode mode,
    std::optional<keysearcher::CpuImplementation> cpu_implementation)
{
    const bool json_output = mode != OfflineTestMode::human;
    const bool conformance_test = mode == OfflineTestMode::conformance_json;
    bool passed = true;
    std::vector<keysearcher::OfflineSelfTestExecutorReport> structured_reports;
    structured_reports.reserve(executors.size());
    for (const keysearcher::ExecutorSpec& executor : executors) {
        const ExecutorPresentation presentation =
            describe_executor(executor, discovered_gpus);
        std::unique_ptr<keysearcher::SearchBackend> backend;
        try {
            if (executor.backend_kind == keysearcher::BackendKind::cpu) {
                keysearcher::platform::apply_cpu_priority(
                    executor.cpu_idle_priority);
            }
            backend = make_backend(
                executor, gpu_providers, cpu_implementation);
            if (!json_output) {
                report_fpga_telemetry(executor, *backend);
            }
            std::optional<keysearcher::BackendSelfTestReport> report;
            std::optional<keysearcher::BackendSelfTestReport>
                randomized_report;
            std::optional<keysearcher::BackendConformanceTestReport>
                conformance_report;
            if (conformance_test) {
                conformance_report = keysearcher::run_backend_conformance_test(
                    *backend, random_self_test_key());
            } else {
                report = keysearcher::run_backend_self_test(*backend);
                randomized_report = qualify_gpu_backend(executor, *backend);
            }
            structured_reports.push_back(
                keysearcher::OfflineSelfTestExecutorReport{
                    std::string(backend->kind()),
                    std::string(backend->backend_version()),
                    std::string(backend->configuration_fingerprint()), report,
                    randomized_report, conformance_report, std::nullopt});
            if (!json_output) {
                std::cout << self_test_summary(presentation.stable_id,
                                              presentation.display_name,
                                              *backend, *report);
                if (randomized_report) {
                    std::cout << randomized_self_test_summary(*randomized_report);
                }
                std::cout << '\n';
            }
        } catch (const std::exception& error) {
            passed = false;
            structured_reports.push_back(
                failed_self_test_report(executor, backend.get()));
            std::ostringstream output;
            output << "FAIL"
                   << "\tstable_id=" << presentation.stable_id
                   << "\tdisplay_name=" << presentation.display_name
                   << "\tbackend_kind=";
            if (backend) {
                output << backend->kind()
                       << "\tbackend_version=" << backend->backend_version()
                       << "\tfingerprint="
                       << backend->configuration_fingerprint();
            } else {
                output << keysearcher::backend_kind_name(executor.backend_kind)
                       << "\tbackend_version=unavailable"
                       << "\tfingerprint=unavailable";
            }
            output << "\terror=" << error.what();
            std::cerr << output.str() << '\n';
        }
    }
    if (json_output) {
        std::cout << keysearcher::serialize_self_test_report(
                         kWorkerVersion, structured_reports)
                  << '\n';
    }
    return passed;
}

keysearcher::NodeIdentity load_or_create_shared_node(
    const std::filesystem::path& path)
{
    std::optional<keysearcher::NodeIdentity> identity =
        keysearcher::load_node_identity(path);
    if (!identity) {
        const keysearcher::NodeIdentity generated{uuid_v4(), base64url_credential()};
        try {
            keysearcher::create_node_identity(path, generated);
            identity = generated;
        } catch (...) {
            /* Another worker process may have won the atomic create. Preserve
             * other creation errors unless a complete identity now exists. */
            identity = keysearcher::load_node_identity(path);
            if (!identity) {
                throw;
            }
        }
    }
    validate_node_identity(*identity);
    return *identity;
}

struct ExecutorRun {
    std::string server;
    std::filesystem::path state_path;
    keysearcher::ExecutorSpec executor;
    ExecutorPresentation presentation;
    // main() owns this immutable registry until every executor future joins.
    const keysearcher::GpuProviderRegistry* gpu_providers;
    std::optional<keysearcher::NodeIdentity> shared_node;
    bool register_only;
};

bool run_executor(const ExecutorRun& run)
{
    if (run.executor.backend_kind == keysearcher::BackendKind::cpu) {
        keysearcher::platform::apply_cpu_priority(
            run.executor.cpu_idle_priority);
    }
    const std::unique_ptr<keysearcher::SearchBackend> backend =
        make_backend(run.executor, *run.gpu_providers);
    report_fpga_telemetry(run.executor, *backend);
    const keysearcher::BackendSelfTestReport self_test =
        keysearcher::run_backend_self_test(*backend);
    const std::optional<keysearcher::BackendSelfTestReport>
        randomized_self_test = qualify_gpu_backend(run.executor, *backend);
    std::cout << self_test_summary(run.presentation.stable_id,
                                  run.presentation.display_name, *backend,
                                  self_test);
    if (randomized_self_test) {
        std::cout << randomized_self_test_summary(*randomized_self_test);
    }
    std::cout << '\n';
    std::optional<std::uint64_t> measured_rate;
    if (run.executor.backend_kind == keysearcher::BackendKind::cpu) {
        measured_rate = backend->benchmark();
        const keysearcher::CpuAdmissionDecision admission =
            keysearcher::evaluate_cpu_admission(
                *measured_rate, run.executor.minimum_rate,
                run.executor.required);
        if (admission != keysearcher::CpuAdmissionDecision::admit) {
            const std::string reason =
                "CPU benchmark " + std::to_string(*measured_rate) +
                " candidates/s across " +
                std::to_string(run.executor.cpu_threads) +
                " configured thread(s) is below the aggregate minimum " +
                std::to_string(run.executor.minimum_rate) + " candidates/s";
            if (admission == keysearcher::CpuAdmissionDecision::reject) {
                throw std::runtime_error(reason);
            }
            std::cout << "Skipping CPU executor: " << reason << ".\n";
            return false;
        }
    }
    keysearcher::WorkerState state(run.state_path);
    const keysearcher::WorkerIdentity identity =
        load_or_create_identity(state, backend->kind(), run.shared_node);
    Worker worker(run.server, identity, state, *backend);
    worker.register_worker();
    std::cout << "Node " << identity.node_id << ", "
              << run.executor.instance_name << " executor "
              << identity.executor_id << " registered.\n";
    if (!run.register_only) {
        worker.run_once(measured_rate);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        const Options options = parse_options(argc, argv);
        const keysearcher::GpuProviderRegistry gpu_providers =
            discover_gpu_providers();
        for (const std::string& warning : gpu_providers.warnings()) {
            std::cerr << "keysearcher_worker: " << warning << '\n';
        }
        const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus =
            gpu_providers.devices();
        if (options.list_devices) {
            std::cout << "cpu\tcpu\tHost CPU\n";
            for (const keysearcher::DiscoveredGpu& device : discovered_gpus) {
                std::cout << device.stable_id << '\t'
                          << device.reference.provider_name
                          << '\t' << device.display_name << '\n';
            }
            for (const keysearcher::ConfiguredFpga& fpga :
                 options.executor_selection.fpgas) {
                std::cout << "fpga-" << fpga.name << "\tfpga\t"
                          << fpga.transport << ':' << fpga.endpoint << '\n';
            }
            return EXIT_SUCCESS;
        }
        const std::vector<keysearcher::ExecutorSpec> executor_specs =
            keysearcher::resolve_executor_specs(
                options.executor_selection, discovered_gpus, options.cpu_threads,
                options.cpu_idle_priority);
        if (options.offline_test != OfflineTestMode::none) {
            return run_offline_self_tests(
                       executor_specs, discovered_gpus, gpu_providers,
                       options.offline_test,
                       options.qualification_cpu_implementation)
                       ? EXIT_SUCCESS
                       : EXIT_FAILURE;
        }
        if (!options.state_path.empty() && executor_specs.size() != 1U) {
            throw std::invalid_argument(
                "multiple executors require --state-dir instead of --state");
        }
        const CurlRuntime curl_runtime;

        if (!options.state_path.empty()) {
            const bool admitted = run_executor(ExecutorRun{
                options.server,
                options.state_path,
                executor_specs.front(),
                describe_executor(executor_specs.front(), discovered_gpus),
                &gpu_providers,
                std::nullopt,
                options.register_only,
            });
            return admitted ? EXIT_SUCCESS : EXIT_FAILURE;
        }

        keysearcher::platform::prepare_private_state_directory(
            options.state_directory);
        const keysearcher::NodeIdentity node = load_or_create_shared_node(
            options.state_directory / "node.identity");
        std::vector<std::future<bool>> executors;
        executors.reserve(executor_specs.size());
        for (const keysearcher::ExecutorSpec& executor : executor_specs) {
            const ExecutorRun run{
                options.server,
                options.state_directory /
                    ("executor-" + executor.instance_name + ".db"),
                executor,
                describe_executor(executor, discovered_gpus),
                &gpu_providers,
                node,
                options.register_only,
            };
            executors.push_back(
                std::async(std::launch::async, run_executor, run));
        }

        bool failed = false;
        std::size_t admitted = 0U;
        for (std::size_t index = 0; index < executors.size(); ++index) {
            try {
                if (executors[index].get()) {
                    ++admitted;
                }
            } catch (const std::exception& error) {
                failed = true;
                std::cerr << "keysearcher_worker ("
                          << executor_specs[index].instance_name
                          << "): " << error.what() << '\n';
            }
        }
        if (!failed && admitted == 0U) {
            std::cerr << "keysearcher_worker: no executor met its admission "
                         "requirements\n";
            failed = true;
        }
        return failed ? EXIT_FAILURE : EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "keysearcher_worker: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
