/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Worker for the CMD05 control plane. It owns a durable anonymous
 * identity, performs a representative benchmark and server-driven backend
 * diagnostics and leases one work unit at a time. Assignment progress and
 * evidence are persisted before network I/O, allowing computation to continue
 * during control-plane outages and exact requests to be replayed on reconnect.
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

#include "delayed_progress.hpp"
#include "executor_config.hpp"
#include "field_diagnostics.hpp"
#include "gpu_provider_registry.hpp"
#include "http_retry.hpp"
#include "http_tls.hpp"
#include "node_state.hpp"
#include "operator_log.hpp"
#include "platform.hpp"
#include "reconnect_policy.hpp"
#include "self_test_report.hpp"
#include "worker_protocol.hpp"
#include "worker_state.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cctype>
#include <ctime>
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
constexpr std::string_view kSourceRevision = KEYSEARCHER_SOURCE_REVISION;
constexpr std::string_view kDefaultServer =
    "https://keysearcher.philpem.me.uk";

struct HttpResponse {
    long status;
    std::string body;
    std::string operation;
};

class TransientHttpFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class IdleShutdown : public std::exception {
public:
    const char* what() const noexcept override
    {
        return "shutdown requested while waiting for the control plane";
    }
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

class SelfTestProgressObserver {
public:
    SelfTestProgressObserver(keysearcher::DelayedProgress& progress,
                             unsigned completed_before_phase,
                             unsigned phase_steps, unsigned total_steps)
        : progress_(progress), completed_before_phase_(completed_before_phase),
          phase_steps_(phase_steps), total_steps_(total_steps)
    {
    }

    void operator()(unsigned completed, unsigned phase_steps) const
    {
        if (phase_steps != phase_steps_ || completed > phase_steps_) {
            throw std::logic_error(
                "backend self-test reported invalid vector progress");
        }
        progress_.update(completed_before_phase_ + completed, total_steps_);
    }

private:
    keysearcher::DelayedProgress& progress_;
    unsigned completed_before_phase_;
    unsigned phase_steps_;
    unsigned total_steps_;
};

std::uint64_t benchmark_backend(keysearcher::OperatorLog& log,
                                std::string_view context,
                                const keysearcher::SearchBackend& backend,
                                std::string_view display_name)
{
    keysearcher::DelayedProgress progress(
        log, std::string(context),
        "Benchmarking " + std::string(display_name));
    const std::uint64_t rate = backend.benchmark();
    progress.complete();
    return rate;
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

struct HttpRequestPolicy {
    unsigned maximum_attempts;
    long timeout_seconds;
    long connect_timeout_seconds;
};

constexpr HttpRequestPolicy kNormalHttpRequest{
    keysearcher::http_retry::kMaximumAttempts, 30L, 10L};
constexpr HttpRequestPolicy kShutdownHttpRequest{1U, 5L, 3L};

class HttpClient {
public:
    HttpClient(std::string server, keysearcher::WorkerIdentity identity,
               keysearcher::WorkerState& state,
               keysearcher::OperatorLog& log, std::string context)
        : server_(std::move(server)), identity_(std::move(identity)), state_(state),
          log_(log), context_(std::move(context))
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
                      bool authenticate = true,
                      bool single_attempt = false) const
    {
        return request(operation, path, body, "POST", authenticate,
                       single_attempt ? kShutdownHttpRequest : kNormalHttpRequest);
    }

    /* Shutdown abandonment is best-effort and must not hold process shutdown
     * behind the normal retry budget. The durable assignment remains locally
     * recoverable if this bounded request cannot reach the server. */
    HttpResponse post_before_shutdown(std::string_view operation,
                                      std::string_view path,
                                      std::string_view body) const
    {
        return request(operation, path, body, "POST", true,
                       kShutdownHttpRequest);
    }

    HttpResponse put(std::string_view operation, std::string_view path,
                     std::string_view body, bool single_attempt = false) const
    {
        return request(operation, path, body, "PUT", true,
                       single_attempt ? kShutdownHttpRequest : kNormalHttpRequest);
    }

    HttpResponse get(std::string_view operation, std::string_view path,
                     bool single_attempt = false) const
    {
        const HttpRequestPolicy& policy = single_attempt ? kShutdownHttpRequest
                                                         : kNormalHttpRequest;
        HttpResponse response = perform(operation, path, {}, "GET", true, {},
                                        policy);
        if (keysearcher::http_retry::is_transient_status(response.status)) {
            throw TransientHttpFailure("Request " + std::string(operation) +
                                       " received transient HTTP " +
                                       std::to_string(response.status));
        }
        return response;
    }

    HttpResponse replay(const keysearcher::PendingRequest& request,
                        bool single_attempt) const
    {
        const HttpRequestPolicy& policy = single_attempt ? kShutdownHttpRequest
                                                         : kNormalHttpRequest;
        HttpResponse response = perform(request.operation, request.path,
                                        request.body, request.method.c_str(), true,
                                        request.idempotency_key, policy);
        if (keysearcher::http_retry::is_transient_status(response.status)) {
            throw TransientHttpFailure("Request " + request.operation +
                                       " received transient HTTP " +
                                       std::to_string(response.status));
        }
        return response;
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

    static void configure_common(CURL* handle, std::string& response_body,
                                 const HttpRequestPolicy& policy)
    {
        curl_easy_setopt(handle, CURLOPT_WRITEFUNCTION, append_response);
        curl_easy_setopt(handle, CURLOPT_WRITEDATA, &response_body);
        curl_easy_setopt(handle, CURLOPT_USERAGENT,
                         "keysearcher/" KEYSEARCHER_VERSION);
        curl_easy_setopt(handle, CURLOPT_TIMEOUT, policy.timeout_seconds);
        curl_easy_setopt(handle, CURLOPT_CONNECTTIMEOUT,
                         policy.connect_timeout_seconds);
        curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
        /* Keep libcurl's certificate and hostname checks explicit. Windows
         * release builds use Schannel and therefore the native certificate
         * store; no private CA bundle or insecure fallback is installed. */
        curl_easy_setopt(handle, CURLOPT_SSL_VERIFYPEER, 1L);
        curl_easy_setopt(handle, CURLOPT_SSL_VERIFYHOST, 2L);
    }

    HttpResponse request(std::string_view operation, std::string_view path,
                         std::string_view body, const char* method,
                         bool authenticate,
                         const HttpRequestPolicy& policy =
                             kNormalHttpRequest) const
    {
        const std::string key = state_.idempotency_key(
            operation, method, path, body, uuid_v4());
        const HttpResponse response =
            perform(operation, path, body, method, authenticate, key, policy);
        if (keysearcher::http_retry::is_transient_status(response.status)) {
            throw TransientHttpFailure("Request " + std::string(operation) +
                                       " received transient HTTP " +
                                       std::to_string(response.status));
        }
        if (!keysearcher::http_retry::is_transient_status(response.status)) {
            state_.complete_operation(operation);
        }
        return response;
    }

    HttpResponse perform(std::string_view operation, std::string_view path,
                         std::string_view body,
                         const char* method, bool authenticate,
                         std::string_view idempotency_key,
                         const HttpRequestPolicy& policy =
                             kNormalHttpRequest) const
    {
        const std::string url = server_ + std::string(path);
        for (unsigned attempt = 1U;
             attempt <= policy.maximum_attempts; ++attempt) {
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
            configure_common(native_handle, response_body, policy);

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
                keysearcher::http_retry::action(
                    attempt, policy.maximum_attempts, result, status);
            if (action == keysearcher::http_retry::Action::return_response) {
                return {status, std::move(response_body), std::string(operation)};
            }
            if (action == keysearcher::http_retry::Action::fail_transport) {
                const std::string message = "Request " +
                    std::string(operation) + " (HTTP " + method +
                    ") failed after " + std::to_string(attempt) + " attempt" +
                    (attempt == 1U ? "" : "s") + ": " +
                    curl_easy_strerror(result);
                if (keysearcher::http_retry::is_transient_transport_failure(
                        result)) {
                    throw TransientHttpFailure(message);
                }
                throw std::runtime_error(message);
            }

            const std::chrono::seconds retry_delay =
                keysearcher::http_retry::delay(attempt, retry_after_seconds);
            std::ostringstream message;
            message << "Request " << operation << " (HTTP " << method << ") ";
            if (result == CURLE_OK) {
                message << "received transient response " << status;
            } else {
                message << "had a transient transport failure: "
                        << curl_easy_strerror(result);
            }
            message << " on attempt " << attempt << "/"
                    << policy.maximum_attempts
                    << "; retrying in " << retry_delay.count() << "s.";
            log_.warning(context_, message.str());
            std::this_thread::sleep_for(retry_delay);
        }
        throw std::logic_error("HTTP retry loop exceeded its attempt limit");
    }

    std::string server_;
    keysearcher::WorkerIdentity identity_;
    keysearcher::WorkerState& state_;
    keysearcher::OperatorLog& log_;
    std::string context_;
};

std::string hex_key(const keysearcher::cmd05::Key& key)
{
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (const std::uint8_t byte : key) {
        output << std::setw(2) << static_cast<unsigned>(byte);
    }
    return output.str();
}

std::string format_count(std::uint64_t value)
{
    std::string formatted = std::to_string(value);
    for (std::size_t position = formatted.size(); position > 3U;
         position -= 3U) {
        formatted.insert(position - 3U, 1U, ',');
    }
    return formatted;
}

std::string single_line_excerpt(std::string_view text)
{
    constexpr std::size_t kMaximumExcerptLength = 512U;
    std::string excerpt(text.substr(0U, kMaximumExcerptLength));
    for (char& character : excerpt) {
        if (character == '\r' || character == '\n') {
            character = ' ';
        }
    }
    if (text.size() > kMaximumExcerptLength) {
        excerpt += "...";
    }
    return excerpt;
}

void require_status(const HttpResponse& response, long first, long second = -1)
{
    if (response.status != first && response.status != second) {
        std::string message = "Request " + response.operation +
                              " failed: server returned HTTP " +
                              std::to_string(response.status);
        if (!response.body.empty()) {
            message += ": " + single_line_excerpt(response.body);
        }
        throw std::runtime_error(message);
    }
}

class Worker {
public:
    enum class AssignmentResult {
        no_work,
        completed,
        abandoned,
    };

    Worker(std::string server, keysearcher::WorkerIdentity identity,
           keysearcher::WorkerState& state,
           const keysearcher::SearchBackend& backend,
           keysearcher::OperatorLog& log, std::string context)
        : identity_(std::move(identity)),
          http_(std::move(server), identity_, state, log, context),
          state_(state), backend_(backend), log_(log),
          context_(std::move(context))
    {
    }

    void register_worker()
    {
        const std::string registration =
            keysearcher::worker_protocol::serialize_node_registration(identity_);
        require_status(wait_for_control_plane([&](bool single_attempt) {
                           return http_.post("register-node", "/api/worker/v1/nodes",
                                             registration, false, single_attempt);
                       }),
                       200, 201);
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        const std::string executor_registration =
            keysearcher::worker_protocol::serialize_executor_registration(
                backend_.kind(), kWorkerVersion, backend_.backend_version(),
                backend_.configuration_fingerprint());
        require_status(wait_for_control_plane([&](bool single_attempt) {
                           return http_.put("register-executor", executor_path,
                                            executor_registration, single_attempt);
                       }),
                       200, 201);
    }

    void report_benchmark(
        std::string_view display_name,
        std::optional<std::uint64_t> measured_rate = std::nullopt)
    {
        const std::uint64_t rate = measured_rate ? *measured_rate
                                                 : benchmark_backend(
                                                       log_, context_, backend_,
                                                       display_name);
        log_.status(context_, "Benchmarked " + std::string(backend_.kind()) +
                                  " backend at " + format_count(rate) +
                                  " candidates/s.");
        const std::string executor_path = "/api/worker/v1/nodes/" + identity_.node_id +
                                          "/executors/" + identity_.executor_id;
        require_status(wait_for_control_plane([&](bool single_attempt) {
                           return http_.post(
                               "benchmark",
                               executor_path + "/benchmark",
                               keysearcher::worker_protocol::serialize_benchmark(rate),
                               true, single_attempt);
                       }),
                       200);
    }

    bool replay_deferred_reports()
    {
        bool benchmark_replayed = false;
        for (const keysearcher::PendingRequest& request :
             state_.pending_operations()) {
            const bool benchmark = request.operation == "benchmark" ||
                                   request.operation.rfind("benchmark:", 0) == 0;
            const bool diagnostic =
                request.operation.rfind("diagnostic:", 0) == 0;
            if (!benchmark && !diagnostic) {
                continue;
            }
            const HttpResponse response = wait_for_control_plane(
                [&](bool single_attempt) {
                    return http_.replay(request, single_attempt);
                });
            require_status(response, 200, diagnostic ? 201 : -1);
            if (diagnostic &&
                !keysearcher::worker_protocol::parse_diagnostic_passed(
                    response.body)) {
                throw std::runtime_error(
                    "backend failed a retained server diagnostic");
            }
            state_.complete_operation(request.operation);
            benchmark_replayed = benchmark_replayed || benchmark;
            log_.status(context_,
                        std::string("Submitted retained ") +
                            (benchmark ? "benchmark" : "diagnostic result") +
                            ".");
        }
        return benchmark_replayed;
    }

    AssignmentResult run_assignment()
    {
        const std::string executor_path = "/api/worker/v1/nodes/" +
                                          identity_.node_id + "/executors/" +
                                          identity_.executor_id;
        std::optional<keysearcher::StoredAssignment> assignment =
            recover_assignment();
        if (!assignment) {
            try {
                assignment = request_assignment(executor_path);
            } catch (const AssignmentAbandoned&) {
                return AssignmentResult::abandoned;
            }
        }
        if (!assignment) {
            if (!idle_) {
                log_.status(context_,
                            "Idle: no work is currently available; checking "
                            "again every 30 seconds.");
                idle_ = true;
            }
            return AssignmentResult::no_work;
        }
        idle_ = false;
        validate_assignment(*assignment);

        // A previous process may have finished the search and persisted its
        // completion before losing the response. Replay that evidence without
        // recomputing the assignment or creating a different completion body.
        if (has_pending_completion(*assignment)) {
            current_assignment_ = &*assignment;
            try {
                flush_assignment_evidence(*assignment);
            } catch (const AssignmentAbandoned&) {
                current_assignment_ = nullptr;
                return AssignmentResult::abandoned;
            }
            current_assignment_ = nullptr;
            state_.clear_assignment();
            log_.status(context_, "Submitted retained completion for assignment " +
                                      assignment->assignment_id + ".");
            return AssignmentResult::completed;
        }

        resume_groups_ = assignment->groups_completed;
        resume_candidates_ = assignment->candidates_tested;
        active_candidates_found_ = assignment->candidates_found;
        active_candidates_tested_ = resume_candidates_;
        if (keysearcher::platform::shutdown_request() !=
            keysearcher::platform::ShutdownRequest::none) {
            report_abandonment(*assignment, std::chrono::milliseconds(1));
            return AssignmentResult::abandoned;
        }

        current_assignment_ = &*assignment;
        next_heartbeat_ = std::chrono::steady_clock::now();
        const auto start = std::chrono::steady_clock::now();
        assignment_started_ = start;
        next_operator_progress_ = start + kOperatorProgressInterval;
        keysearcher::SearchResult result{};
        try {
            abandon_if_requested();
            result = backend_.search(
                assignment->first_group + resume_groups_, assignment->end_group,
                assignment->target,
                std::bind(&Worker::report_candidate, this, std::placeholders::_1),
                std::bind(&Worker::report_progress, this, std::placeholders::_1));
        } catch (const AssignmentAbandoned&) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            current_assignment_ = nullptr;
            report_abandonment(*assignment, elapsed);
            return AssignmentResult::abandoned;
        } catch (...) {
            current_assignment_ = nullptr;
            throw;
        }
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
        const std::uint64_t reported_elapsed =
            elapsed_ms == 0 ? 1U : static_cast<std::uint64_t>(elapsed_ms);
        const std::string completion =
            keysearcher::worker_protocol::serialize_completion(
                active_candidates_found_ != 0U
                    ? keysearcher::worker_protocol::CompletionOutcome::candidate_reported
                    : keysearcher::worker_protocol::CompletionOutcome::not_found,
                total_candidates,
                reported_elapsed);
        state_.store_completion(assignment->assignment_id,
                                assignment_path(*assignment) + "/completion",
                                completion, uuid_v4());
        current_assignment_ = &*assignment;
        try {
            flush_assignment_evidence(*assignment);
        } catch (const AssignmentAbandoned&) {
            current_assignment_ = nullptr;
            log_.warning(
                context_, "Retained completed assignment " +
                              assignment->assignment_id +
                              " for evidence replay after restart.");
            return AssignmentResult::abandoned;
        }
        current_assignment_ = nullptr;
        state_.clear_assignment();
        const std::uint64_t measured_rate =
            average_rate(result.candidates_tested, reported_elapsed);
        log_.status(context_,
                    "Completed assignment " + assignment->assignment_id + ": " +
                        format_count(total_candidates) + " total candidates; " +
                        format_count(result.candidates_tested) +
                        " searched in this run in " +
                        std::to_string(reported_elapsed) + " ms (" +
                        format_count(measured_rate) +
                        " candidates/s); found " +
                        format_count(active_candidates_found_) + ".");
        return AssignmentResult::completed;
    }

private:
    class AssignmentAbandoned {};

    class DiagnosticProgressReporter {
    public:
        DiagnosticProgressReporter(keysearcher::DelayedProgress& progress,
                                   std::uint64_t total_groups)
            : progress_(progress), total_groups_(total_groups)
        {
        }

        void operator()(std::uint64_t groups_completed) const
        {
            Worker::abandon_if_requested();
            progress_.update(groups_completed, total_groups_);
        }

    private:
        keysearcher::DelayedProgress& progress_;
        std::uint64_t total_groups_;
    };

    static std::uint64_t average_rate(std::uint64_t candidates,
                                      std::uint64_t elapsed_milliseconds)
    {
        const long double rate = static_cast<long double>(candidates) * 1000.0L /
                                 static_cast<long double>(elapsed_milliseconds);
        const long double maximum = static_cast<long double>(
            std::numeric_limits<std::uint64_t>::max());
        return rate >= maximum ? std::numeric_limits<std::uint64_t>::max()
                               : static_cast<std::uint64_t>(rate);
    }

    double reconnect_jitter() const
    {
        std::uint16_t random = 0;
        keysearcher::platform::secure_random(&random, sizeof(random));
        return static_cast<double>(random) /
                   static_cast<double>(std::numeric_limits<std::uint16_t>::max()) *
                   2.0 -
               1.0;
    }

    void record_control_plane_failure(bool active_assignment)
    {
        const bool was_offline = reconnect_.offline();
        const auto delay = reconnect_.record_failure(
            keysearcher::ReconnectPolicy::Clock::now(), reconnect_jitter());
        if (!was_offline) {
            if (active_assignment) {
                log_.warning(context_,
                             "Control plane unavailable; continuing the current "
                             "assignment locally.");
            } else {
                log_.warning(context_,
                             "Control plane unavailable; waiting to reconnect.");
            }
        }
        if (delay > last_logged_reconnect_delay_) {
            const auto display_delay = std::chrono::duration_cast<
                std::chrono::seconds>(delay + std::chrono::milliseconds(999));
            log_.status(context_, "Retrying the control plane in " +
                                      std::to_string(display_delay.count()) +
                                      " seconds.");
            last_logged_reconnect_delay_ = delay;
        }
    }

    void record_control_plane_success()
    {
        if (reconnect_.offline()) {
            log_.status(context_,
                        "Control plane connection restored; submitting retained "
                        "evidence.");
        }
        reconnect_.record_success();
        last_logged_reconnect_delay_ = std::chrono::milliseconds::zero();
    }

    void wait_for_reconnect()
    {
        const bool elapsed = keysearcher::interruptible_wait_until(
            reconnect_.next_attempt(),
            [] { return keysearcher::ReconnectPolicy::Clock::now(); },
            [](std::chrono::milliseconds delay) {
                std::this_thread::sleep_for(delay);
            },
            [&] {
                const auto request = keysearcher::platform::shutdown_request();
                return request == keysearcher::platform::ShutdownRequest::abandon ||
                       (current_assignment_ == nullptr &&
                        request != keysearcher::platform::ShutdownRequest::none);
            });
        if (!elapsed) {
            if (current_assignment_ != nullptr &&
                keysearcher::platform::shutdown_request() ==
                    keysearcher::platform::ShutdownRequest::abandon) {
                throw AssignmentAbandoned{};
            }
            throw IdleShutdown{};
        }
    }

    template <typename Operation>
    HttpResponse wait_for_control_plane(Operation operation)
    {
        for (;;) {
            if (reconnect_.offline()) {
                wait_for_reconnect();
            }
            try {
                HttpResponse response = operation(reconnect_.offline());
                record_control_plane_success();
                return response;
            } catch (const TransientHttpFailure&) {
                record_control_plane_failure(current_assignment_ != nullptr);
            }
        }
    }

    bool has_pending_completion(
        const keysearcher::StoredAssignment& assignment) const
    {
        const std::string operation = "completion:" + assignment.assignment_id;
        const auto requests =
            state_.pending_assignment_evidence(assignment.assignment_id);
        return std::any_of(requests.begin(), requests.end(),
                           [&](const keysearcher::PendingAssignmentEvidence& evidence) {
                               return evidence.kind ==
                                          keysearcher::AssignmentEvidenceKind::completion &&
                                      evidence.request.operation == operation;
                           });
    }

    bool submit_pending_evidence_once(
        const keysearcher::StoredAssignment& assignment,
        bool force_single_attempt = false,
        std::size_t maximum_requests = std::numeric_limits<std::size_t>::max())
    {
        const bool single_attempt = force_single_attempt || reconnect_.offline();
        const auto requests =
            state_.pending_assignment_evidence(assignment.assignment_id);
        std::size_t submitted = 0;
        for (const keysearcher::PendingAssignmentEvidence& evidence : requests) {
            if (submitted == maximum_requests) {
                return false;
            }
            try {
                const keysearcher::PendingRequest& request = evidence.request;
                const HttpResponse response = http_.replay(request, single_attempt);
                const bool allows_created =
                    evidence.kind != keysearcher::AssignmentEvidenceKind::heartbeat;
                require_status(response, 200,
                               allows_created ? 201 : -1);
                state_.acknowledge_assignment_evidence(request.operation);
                record_control_plane_success();
                if (evidence.kind ==
                    keysearcher::AssignmentEvidenceKind::candidate) {
                    const std::size_t separator = request.operation.rfind(':');
                    const std::string candidate = separator == std::string::npos
                        ? request.operation
                        : request.operation.substr(separator + 1U);
                    log_.status(context_, "Server acknowledged candidate " +
                                              candidate + ".");
                }
                ++submitted;
            } catch (const TransientHttpFailure&) {
                record_control_plane_failure(true);
                return false;
            }
        }
        return true;
    }

    void flush_assignment_evidence(
        const keysearcher::StoredAssignment& assignment)
    {
        for (;;) {
            if (reconnect_.offline()) {
                wait_for_reconnect();
            }
            if (submit_pending_evidence_once(assignment)) {
                return;
            }
        }
    }

    static std::uint64_t elapsed_milliseconds(
        std::chrono::steady_clock::duration elapsed)
    {
        const auto milliseconds =
            std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        return milliseconds <= 0 ? 1U : static_cast<std::uint64_t>(milliseconds);
    }

    static void abandon_if_requested()
    {
        if (keysearcher::platform::shutdown_request() ==
            keysearcher::platform::ShutdownRequest::abandon) {
            throw AssignmentAbandoned{};
        }
    }

    void report_abandonment(
        const keysearcher::StoredAssignment& assignment,
        std::chrono::steady_clock::duration elapsed)
    {
        // Candidate evidence must precede a terminal completion. If it cannot
        // be delivered in this bounded shutdown attempt, retain the assignment
        // rather than make those candidates inadmissible.
        if (!submit_pending_evidence_once(assignment, true, 1U)) {
            log_.warning(
                context_,
                "Could not submit retained assignment evidence before shutdown. "
                "Its local checkpoint was retained for recovery.");
            return;
        }
        const std::uint64_t reported_elapsed = elapsed_milliseconds(elapsed);
        const std::string completion =
            keysearcher::worker_protocol::serialize_completion(
                keysearcher::worker_protocol::CompletionOutcome::execution_error,
                active_candidates_tested_, reported_elapsed);
        try {
            require_status(
                http_.post_before_shutdown(
                    "completion:" + assignment.assignment_id + ":" +
                        std::to_string(reported_elapsed),
                    assignment_path(assignment) + "/completion", completion),
                200, 201);
            state_.clear_assignment();
            log_.status(context_, "Released assignment " +
                                      assignment.assignment_id + " after " +
                                      format_count(active_candidates_tested_) +
                                      " completed candidates.");
        } catch (const std::exception& error) {
            log_.warning(context_, "Could not release assignment " +
                                       assignment.assignment_id + ": " +
                                       error.what() +
                                       ". Its local checkpoint was retained for "
                                       "recovery.");
        }
    }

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
        const HttpResponse response = wait_for_control_plane(
            [&](bool single_attempt) {
                return http_.get("recover-assignment",
                                 assignment_path(*assignment), single_attempt);
            });
        require_status(response, 200);
        const std::string remote_state =
            keysearcher::worker_protocol::parse_assignment_state(
                response.body, assignment->assignment_id);
        /* A forced-shutdown completion moves the remote assignment to failed.
         * If its response was lost, the retained local copy must not block the
         * next process from requesting the now-reassignable work. */
        if (remote_state == "completed" || remote_state == "cancelled" ||
            remote_state == "failed") {
            state_.clear_assignment();
            return std::nullopt;
        }
        if (remote_state != "leased" && remote_state != "expired") {
            throw std::runtime_error("server returned unsupported assignment state: " +
                                     remote_state);
        }
        log_.status(context_, "Resuming assignment " + assignment->assignment_id +
                                  " after " +
                                  format_count(assignment->groups_completed) +
                                  " completed fibre groups.");
        return assignment;
    }

    std::optional<keysearcher::StoredAssignment> request_assignment(
        const std::string& executor_path)
    {
        for (;;) {
            if (keysearcher::platform::shutdown_request() !=
                keysearcher::platform::ShutdownRequest::none) {
                return std::nullopt;
            }
            const HttpResponse work = wait_for_control_plane([&](bool single_attempt) {
                return http_.post("request-work", executor_path + "/work", "{}",
                                  true, single_attempt);
            });
            require_status(work, 200, 201);
            if (work.status == 200) {
                return std::nullopt;
            }
            keysearcher::worker_protocol::Work decoded =
                keysearcher::worker_protocol::parse_work(work.body);
            if (std::holds_alternative<keysearcher::worker_protocol::Diagnostic>(
                    decoded)) {
                run_diagnostic(
                    executor_path,
                    std::get<keysearcher::worker_protocol::Diagnostic>(decoded));
                continue;
            }
            keysearcher::StoredAssignment assignment =
                std::get<keysearcher::StoredAssignment>(std::move(decoded));
            validate_assignment(assignment);
            state_.store_assignment(assignment);
            log_.status(
                context_, "Received assignment " + assignment.assignment_id +
                              ": " +
                              format_count(assignment.end_group -
                                           assignment.first_group) +
                              " fibre groups, " +
                              format_count(assignment.candidate_count) +
                              " candidates.");
            return assignment;
        }
    }

    void run_diagnostic(
        const std::string& executor_path,
        const keysearcher::worker_protocol::Diagnostic& diagnostic)
    {
        const std::uint64_t group_count = diagnostic.end_group -
                                          diagnostic.first_group;
        log_.status(context_, "Running server-requested backend diagnostic " +
                                  diagnostic.diagnostic_id + ".");
        keysearcher::DelayedProgress progress(
            log_, context_, "Backend diagnostic " + diagnostic.diagnostic_id);
        std::optional<keysearcher::cmd05::Key> candidate;
        const keysearcher::SearchResult result = backend_.search(
            diagnostic.first_group, diagnostic.end_group, diagnostic.target,
            [&candidate](const keysearcher::cmd05::Key& found) {
                if (!candidate) {
                    candidate = found;
                }
            },
            DiagnosticProgressReporter(progress, group_count));
        progress.complete();
        if (result.candidates_tested != diagnostic.candidate_count) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend did not complete its diagnostic");
        }

        const std::string evidence =
            keysearcher::worker_protocol::serialize_diagnostic_result(
                diagnostic.configuration_generation, candidate);
        const HttpResponse completion = wait_for_control_plane([&](bool single_attempt) {
            return http_.post(
                "diagnostic:" + diagnostic.diagnostic_id + ":" +
                    std::to_string(diagnostic.configuration_generation),
                executor_path + "/diagnostics/" + diagnostic.diagnostic_id,
                evidence, true, single_attempt);
        });
        require_status(completion, 200, 201);
        if (!keysearcher::worker_protocol::parse_diagnostic_passed(
                completion.body)) {
            throw std::runtime_error(std::string(backend_.kind()) +
                                     " backend failed diagnostic " +
                                     diagnostic.diagnostic_id);
        }
        log_.status(context_, "Passed backend diagnostic " +
                                  diagnostic.diagnostic_id + ".");
    }

    static void validate_assignment(
        const keysearcher::StoredAssignment& assignment)
    {
        if (assignment.first_group >= assignment.end_group) {
            throw std::runtime_error("stored assignment has an empty group range");
        }
        if (!looks_like_uuid(assignment.assignment_id) ||
            !looks_like_uuid(assignment.work_unit_id) ||
            (!assignment.campaign_id.empty() &&
             !looks_like_uuid(assignment.campaign_id)) ||
            assignment.campaign_version == 0U ||
            assignment.generator_version !=
                keysearcher::worker_protocol::kSupportedGeneratorVersion) {
            throw std::runtime_error(
                "stored assignment has unsupported campaign metadata");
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
        const bool inserted = state_.persist_candidate(
            current_assignment_->assignment_id, candidate,
            assignment_path(*current_assignment_) + "/candidates",
            keysearcher::worker_protocol::serialize_candidate(key), uuid_v4());
        if (inserted) {
            ++active_candidates_found_;
            log_.status(context_, "Retained candidate " + candidate +
                                      " pending server acknowledgement.");
        }
        if (reconnect_.attempt_permitted(
                keysearcher::ReconnectPolicy::Clock::now())) {
            static_cast<void>(
                submit_pending_evidence_once(*current_assignment_, false, 1U));
        }
    }

    void report_progress(std::uint64_t newly_completed_groups)
    {
        const std::uint64_t total_groups = resume_groups_ + newly_completed_groups;
        const std::uint64_t newly_tested = keysearcher::cmd05::candidate_count(
            current_assignment_->first_group + resume_groups_,
            current_assignment_->first_group + total_groups);
        state_.checkpoint(total_groups, resume_candidates_ + newly_tested,
                          active_candidates_found_);
        active_candidates_tested_ = resume_candidates_ + newly_tested;
        abandon_if_requested();

        const auto now = std::chrono::steady_clock::now();
        if (now >= next_operator_progress_) {
            report_operator_progress(now);
            next_operator_progress_ = now + kOperatorProgressInterval;
        }
        if (now < next_heartbeat_) {
            return;
        }
        const std::string body =
            keysearcher::worker_protocol::serialize_heartbeat(total_groups);
        state_.store_latest_heartbeat(
            current_assignment_->assignment_id,
            assignment_path(*current_assignment_) + "/heartbeat", body, uuid_v4());
        if (reconnect_.attempt_permitted(
                keysearcher::ReconnectPolicy::Clock::now())) {
            static_cast<void>(
                submit_pending_evidence_once(*current_assignment_, false, 1U));
        }
        next_heartbeat_ = now + std::chrono::seconds(
                                    current_assignment_->heartbeat_interval_seconds);
    }

    void report_operator_progress(std::chrono::steady_clock::time_point now)
    {
        const std::uint64_t candidate_count = current_assignment_->candidate_count;
        const long double completion = candidate_count == 0U
            ? 0.0L
            : static_cast<long double>(active_candidates_tested_) * 100.0L /
                  static_cast<long double>(candidate_count);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            now - assignment_started_);
        const std::uint64_t newly_tested = active_candidates_tested_ -
                                           resume_candidates_;
        const std::uint64_t rate = elapsed.count() <= 0
            ? 0U
            : average_rate(newly_tested,
                           static_cast<std::uint64_t>(elapsed.count()));
        std::ostringstream message;
        message << "Assignment " << current_assignment_->assignment_id << ": "
                << std::fixed << std::setprecision(1)
                << static_cast<double>(completion) << "% complete ("
                << format_count(active_candidates_tested_) << " of "
                << format_count(candidate_count) << " candidates; "
                << format_count(rate) << " candidates/s).";
        log_.status(context_, message.str());
    }

    keysearcher::WorkerIdentity identity_;
    HttpClient http_;
    keysearcher::WorkerState& state_;
    const keysearcher::SearchBackend& backend_;
    keysearcher::OperatorLog& log_;
    std::string context_;
    const keysearcher::StoredAssignment* current_assignment_ = nullptr;
    std::uint64_t resume_groups_ = 0;
    std::uint64_t resume_candidates_ = 0;
    std::uint64_t active_candidates_found_ = 0;
    std::uint64_t active_candidates_tested_ = 0;
    std::chrono::steady_clock::time_point next_heartbeat_{};
    static constexpr std::chrono::seconds kOperatorProgressInterval{30};
    std::chrono::steady_clock::time_point assignment_started_{};
    std::chrono::steady_clock::time_point next_operator_progress_{};
    bool idle_ = false;
    keysearcher::ReconnectPolicy reconnect_;
    std::chrono::milliseconds last_logged_reconnect_delay_{};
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
    bool cpu_idle_priority = true;
    bool cpu_options_set = false;
    bool backend_option_set = false;
    GpuOptionMode gpu_option_mode = GpuOptionMode::unspecified;
    bool list_devices = false;
    OfflineTestMode offline_test = OfflineTestMode::none;
    std::string qualification_backend;
    std::optional<keysearcher::CpuImplementation>
        qualification_cpu_implementation;
    bool register_only = false;
    bool once = false;
    std::filesystem::path diagnostic_bundle_path;
    std::string artifact_sha256;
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

bool option_requires_value(std::string_view argument)
{
    return argument == "--server" || argument == "--state" ||
           argument == "--state-dir" || argument == "--gpus" ||
           argument == "--gpu" || argument == "--fpga" ||
           argument == "--backend" || argument == "--cpu-threads" ||
           argument == "--cpu-priority" || argument == "--cpu-min-rate" ||
           argument == "--qualification-backend" ||
           argument == "--qualification-cpu-implementation" ||
           argument == "--diagnostic-bundle" ||
           argument == "--artifact-sha256";
}

Options parse_options(int argc, char** argv)
{
    Options options;
    const keysearcher::platform::CpuTopology topology =
        keysearcher::platform::available_cpu_topology();
    options.cpu_threads = keysearcher::recommended_cpu_threads(
        topology.logical_processors, topology.physical_cores);
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (option_requires_value(argument)) {
            if (index + 1 >= argc) {
                throw std::invalid_argument(argument + " requires a value");
            }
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
            } else if (argument == "--diagnostic-bundle") {
                options.diagnostic_bundle_path = value;
            } else if (argument == "--artifact-sha256") {
                options.artifact_sha256 = value;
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
        } else if (argument == "--once") {
            options.once = true;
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
    const bool diagnostic_mode = !options.diagnostic_bundle_path.empty();
    if (has_state_file && has_state_directory) {
        throw std::invalid_argument(
            "--state and --state-dir cannot be combined; choose one state location");
    }
    if (diagnostic_mode) {
        if (options.artifact_sha256.empty()) {
            throw std::invalid_argument(
                "--diagnostic-bundle requires --artifact-sha256");
        }
        if (!options.server.empty() || has_state_file || options.register_only ||
            options.once ||
            options.list_devices || options.offline_test != OfflineTestMode::none ||
            options.backend_option_set || options.cpu_options_set ||
            !options.executor_selection.fpgas.empty() ||
            !options.qualification_backend.empty() ||
            options.qualification_cpu_implementation) {
            throw std::invalid_argument(
                "--diagnostic-bundle is an offline GPU mode and cannot be "
                "combined with campaign, CPU, FPGA, qualification or listing options");
        }
        if (options.gpu_option_mode == GpuOptionMode::disabled) {
            throw std::invalid_argument(
                "--diagnostic-bundle cannot be combined with --no-gpus");
        }
        options.executor_selection.enable_cpu = false;
        options.executor_selection.enable_gpus = true;
        options.executor_selection.enable_fpgas = false;
        options.executor_selection.require_gpu = false;
    } else if (!options.artifact_sha256.empty()) {
        throw std::invalid_argument(
            "--artifact-sha256 requires --diagnostic-bundle");
    }
    if (options.offline_test != OfflineTestMode::none &&
        (!options.server.empty() || has_state_file || has_state_directory ||
         options.register_only || options.once || options.list_devices)) {
        throw std::invalid_argument(
            "--self-test is an offline mode and cannot be combined with "
            "--server, --state, --state-dir, --register-only, --once or "
            "--list-devices");
    }
    if (options.register_only && options.once) {
        throw std::invalid_argument(
            "--once cannot be combined with --register-only");
    }
    if (options.list_devices && options.once) {
        throw std::invalid_argument(
            "--once cannot be combined with --list-devices");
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
        options.gpu_option_mode == GpuOptionMode::enabled) {
        throw std::invalid_argument(
            "--backend cannot be combined with --gpus, --gpu or --require-gpu; "
            "select GPU backends in the --backend list");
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
        if (has_cuda && options.gpu_option_mode == GpuOptionMode::disabled) {
            throw std::invalid_argument(
                "--backend includes cuda but --no-gpus disables GPU execution");
        }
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
    const bool campaign_mode = !options.list_devices &&
                               options.offline_test == OfflineTestMode::none &&
                               !diagnostic_mode;
    if (campaign_mode) {
        if (options.server.empty()) {
            options.server = kDefaultServer;
        }
        if (!has_state_file && !has_state_directory) {
            options.state_directory =
                keysearcher::platform::default_state_directory();
        }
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
    std::string_view stable_id,
    const keysearcher::SearchBackend& backend,
    const keysearcher::BackendSelfTestReport& report)
{
    const keysearcher::BackendSelfTestVectorReport& positive = report.positive;
    const keysearcher::BackendSelfTestVectorReport& negative = report.negative;
    std::ostringstream output;
    output << "Startup diagnostics passed";
    if (stable_id != "cpu") {
        output << " for device " << stable_id;
    }
    output << ": found the known key ("
           << format_count(positive.candidates_found) << " of "
           << format_count(positive.candidates_tested)
           << " candidates) and correctly rejected the absent key ("
           << format_count(negative.candidates_found) << " of "
           << format_count(negative.candidates_tested)
           << " candidates matched). Backend implementation: "
           << backend.backend_version() << '.';
    return output.str();
}

std::string randomized_self_test_summary(
    const keysearcher::BackendSelfTestReport& report)
{
    std::ostringstream output;
    output << "Randomized maximum-workload diagnostic passed: found the known "
              "key ("
           << format_count(report.positive.candidates_found) << " of "
           << format_count(report.positive.candidates_tested)
           << " candidates) and correctly rejected the absent key ("
           << format_count(report.negative.candidates_found) << " of "
           << format_count(report.negative.candidates_tested)
           << " candidates matched).";
    return output.str();
}

void report_startup_diagnostic(
    keysearcher::OperatorLog& log,
    const keysearcher::ExecutorSpec& executor,
    const ExecutorPresentation& presentation)
{
    std::ostringstream message;
    message << "Checking backend";
    if (executor.backend_kind == keysearcher::BackendKind::cpu) {
        message << " with " << executor.cpu_threads << " thread"
                << (executor.cpu_threads == 1U ? "" : "s") << " at "
                << (executor.cpu_idle_priority ? "idle" : "normal")
                << " priority";
    }
    message << "...";
    log.status(presentation.display_name, message.str());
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
    keysearcher::OperatorLog& log,
    const keysearcher::ExecutorSpec& executor,
    const ExecutorPresentation& presentation,
    const keysearcher::SearchBackend& backend)
{
    if (executor.backend_kind != keysearcher::BackendKind::fpga) {
        return;
    }
    const auto* fpga = dynamic_cast<const keysearcher::FpgaBackend*>(&backend);
    if (fpga == nullptr) {
        log.warning(presentation.display_name,
                    "FPGA backend does not expose its telemetry interface.");
        return;
    }
    try {
        const std::optional<keysearcher::FpgaTelemetry> telemetry =
            fpga->telemetry();
        if (!telemetry) {
            log.status(presentation.display_name,
                       "FPGA telemetry has not produced a sample yet.");
            return;
        }
        std::ostringstream output;
        output << "FPGA telemetry sample " << telemetry->sample_counter << ": "
               << std::fixed << std::setprecision(2)
               << telemetry->temperature_celsius << " C, "
               << std::setprecision(3)
               << "VCCINT " << telemetry->vccint_volts << " V, VCCAUX "
               << telemetry->vccaux_volts << " V; status "
               << fpga_telemetry_status(telemetry->status)
               << " (raw status 0x" << std::hex << std::setfill('0')
               << std::setw(2) << static_cast<unsigned>(telemetry->status)
               << ", temperature 0x" << std::setw(4)
               << telemetry->temperature_raw << ", VCCINT 0x" << std::setw(4)
               << telemetry->vccint_raw << ", VCCAUX 0x" << std::setw(4)
               << telemetry->vccaux_raw << ").";
        log.status(presentation.display_name, output.str());
    } catch (const std::exception& error) {
        log.warning(presentation.display_name,
                    "FPGA telemetry unavailable: " +
                        std::string(error.what()));
    }
}

std::optional<keysearcher::BackendSelfTestReport> qualify_gpu_backend(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::SearchBackend& backend,
    const keysearcher::BackendSelfTestProgressCallback& progress_callback = {})
{
    if (executor.backend_kind != keysearcher::BackendKind::gpu) {
        return std::nullopt;
    }
    return keysearcher::run_backend_randomized_self_test(
        backend, random_self_test_key(), progress_callback);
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
    keysearcher::OperatorLog& log,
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
            std::optional<keysearcher::DelayedProgress> diagnostic_progress;
            keysearcher::BackendSelfTestProgressCallback smoke_progress;
            keysearcher::BackendSelfTestProgressCallback randomized_progress;
            if (!json_output) {
                report_startup_diagnostic(log, executor, presentation);
                const unsigned total_steps =
                    keysearcher::kBackendSmokeSelfTestVectorCount +
                    (executor.backend_kind == keysearcher::BackendKind::gpu
                         ? keysearcher::kBackendRandomizedSelfTestVectorCount
                         : 0U);
                diagnostic_progress.emplace(
                    log, presentation.display_name, "Startup diagnostics");
                smoke_progress = SelfTestProgressObserver(
                    *diagnostic_progress, 0U,
                    keysearcher::kBackendSmokeSelfTestVectorCount,
                    total_steps);
                randomized_progress = SelfTestProgressObserver(
                    *diagnostic_progress,
                    keysearcher::kBackendSmokeSelfTestVectorCount,
                    keysearcher::kBackendRandomizedSelfTestVectorCount,
                    total_steps);
            }
            if (executor.backend_kind == keysearcher::BackendKind::cpu) {
                keysearcher::platform::apply_cpu_priority(
                    executor.cpu_idle_priority);
            }
            backend = make_backend(
                executor, gpu_providers, cpu_implementation);
            if (!json_output) {
                report_fpga_telemetry(log, executor, presentation, *backend);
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
                report = keysearcher::run_backend_self_test(
                    *backend, smoke_progress);
                randomized_report = qualify_gpu_backend(
                    executor, *backend, randomized_progress);
                if (diagnostic_progress) {
                    diagnostic_progress->complete();
                }
            }
            structured_reports.push_back(
                keysearcher::OfflineSelfTestExecutorReport{
                    std::string(backend->kind()),
                    std::string(backend->backend_version()),
                    std::string(backend->configuration_fingerprint()), report,
                    randomized_report, conformance_report, std::nullopt});
            if (!json_output) {
                log.status(presentation.display_name,
                           self_test_summary(presentation.stable_id, *backend,
                                             *report));
                if (randomized_report) {
                    log.status(
                        presentation.display_name,
                        randomized_self_test_summary(*randomized_report));
                }
            }
        } catch (const std::exception& error) {
            passed = false;
            structured_reports.push_back(
                failed_self_test_report(executor, backend.get()));
            std::ostringstream message;
            message << "Startup diagnostics failed";
            if (backend) {
                message << " for backend " << backend->backend_version();
            }
            message << ": " << error.what();
            log.error(presentation.display_name, message.str());
        }
    }
    if (json_output) {
        std::cout << keysearcher::serialize_self_test_report(
                         kWorkerVersion, structured_reports)
                  << '\n';
    }
    return passed;
}

struct DiagnosticAttempt {
    std::string backend_version = "unavailable";
    std::string configuration_fingerprint = "unavailable";
    std::optional<keysearcher::BackendConformanceTestReport> report;
    std::string failed_stage;
    std::vector<std::string> errors;
    std::uint64_t duration_ms = 0U;
};

void append_exception_chain(const std::exception& error,
                            std::vector<std::string>& chain)
{
    chain.push_back(error.what());
    try {
        std::rethrow_if_nested(error);
    } catch (const std::exception& nested) {
        append_exception_chain(nested, chain);
    } catch (...) {
        chain.push_back("non-standard nested exception");
    }
}

keysearcher::cmd05::Key field_diagnostic_challenge()
{
    /* This fixed, synthetic vector is unrelated to a campaign. A stable vector
     * lets a maintainer reproduce a report without serializing a candidate key
     * or search target into the bundle. */
    return keysearcher::make_maximum_fibre_challenge(
        std::array<std::uint8_t, 4U>{0x39U, 0xA7U, 0x14U, 0xE2U});
}

std::string diagnostic_capture_time()
{
    const std::time_t now = std::chrono::system_clock::to_time_t(
        std::chrono::system_clock::now());
    std::tm utc{};
#ifdef _WIN32
    if (gmtime_s(&utc, &now) != 0) {
#else
    if (gmtime_r(&now, &utc) == nullptr) {
#endif
        throw std::runtime_error("cannot convert diagnostic capture time");
    }
    std::ostringstream output;
    output << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return output.str();
}

DiagnosticAttempt run_field_diagnostic_attempt(
    const keysearcher::ExecutorSpec& executor,
    const keysearcher::GpuProviderRegistry& gpu_providers)
{
    DiagnosticAttempt attempt;
    const auto started = std::chrono::steady_clock::now();
    std::unique_ptr<keysearcher::SearchBackend> backend;
    try {
        attempt.failed_stage = "device_creation";
        backend = make_backend(executor, gpu_providers);
        attempt.backend_version = std::string(backend->backend_version());
        attempt.configuration_fingerprint =
            std::string(backend->configuration_fingerprint());
        attempt.failed_stage = "conformance";
        attempt.report = keysearcher::run_backend_conformance_test(
            *backend, field_diagnostic_challenge());
        attempt.failed_stage.clear();
    } catch (const std::exception& error) {
        append_exception_chain(error, attempt.errors);
    } catch (...) {
        attempt.errors.push_back("non-standard diagnostic exception");
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    attempt.duration_ms = static_cast<std::uint64_t>(elapsed.count());
    return attempt;
}

std::string classify_field_diagnostic_failure(
    const DiagnosticAttempt& attempt)
{
    if (attempt.failed_stage == "device_creation") {
        return "runtime_driver_or_device_creation_failure";
    }
    std::string combined;
    for (const std::string& error : attempt.errors) {
        combined += error;
        combined.push_back(' ');
    }
    for (char& character : combined) {
        character = static_cast<char>(
            std::tolower(static_cast<unsigned char>(character)));
    }
    if (combined.find("candidate count") != std::string::npos ||
        combined.find("progress") != std::string::npos) {
        return "accounting_or_progress_mismatch";
    }
    if (combined.find("candidate rejected") != std::string::npos ||
        combined.find("did not recover") != std::string::npos ||
        combined.find("unexpected candidate") != std::string::npos) {
        return "hardware_result_mismatch";
    }
    if (combined.find("provider_status=") != std::string::npos ||
        combined.find("hip_status=") != std::string::npos ||
        combined.find("sycl_error=") != std::string::npos ||
        combined.find("cuda_status=") != std::string::npos) {
        return "provider_runtime_operation_failure";
    }
    return "conformance_failure";
}

bool gpu_selected_for_diagnostics(
    const keysearcher::DiscoveredGpu& device,
    const keysearcher::ExecutorSelection& selection)
{
    return selection.gpu_ids.empty() ||
           std::find(selection.gpu_ids.begin(), selection.gpu_ids.end(),
                     device.stable_id) != selection.gpu_ids.end();
}

std::optional<std::string> diagnostic_node_id(
    const std::filesystem::path& state_directory)
{
    if (state_directory.empty()) {
        return std::nullopt;
    }
    const std::optional<keysearcher::NodeIdentity> identity =
        keysearcher::load_node_identity(state_directory / "node.identity");
    if (!identity) {
        return std::nullopt;
    }
    validate_node_identity(*identity);
    return identity->node_id;
}

bool run_field_diagnostics(
    keysearcher::OperatorLog& log,
    const Options& options,
    const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus,
    const keysearcher::GpuProviderRegistry& gpu_providers)
{
    log.status("Running offline GPU field diagnostics; no results will be "
               "uploaded automatically.");
    keysearcher::FieldDiagnosticBundle bundle{
        diagnostic_capture_time(), "fail", std::string(kWorkerVersion),
        std::string(kSourceRevision),
        options.artifact_sha256, diagnostic_node_id(options.state_directory),
        keysearcher::platform::diagnostic_system_information(),
        gpu_providers.warnings(), {}};

    bool passed = true;
    std::size_t selected_count = 0U;
    for (const keysearcher::DiscoveredGpu& device : discovered_gpus) {
        if (!gpu_selected_for_diagnostics(device,
                                          options.executor_selection)) {
            continue;
        }
        ++selected_count;
        log.status(device.display_name,
                   "Running field-diagnostic conformance checks...");
        const keysearcher::ExecutorSpec executor{
            "diagnostic-gpu", keysearcher::BackendKind::gpu, 0U, false,
            0U, true, device.reference, std::nullopt};
        keysearcher::DelayedProgress first_progress(
            log, device.display_name, "Field-diagnostic conformance checks");
        const DiagnosticAttempt first =
            run_field_diagnostic_attempt(executor, gpu_providers);
        first_progress.complete();
        keysearcher::FieldDiagnosticExecutor report;
        report.provider_kind = device.reference.provider_name;
        report.device_class = keysearcher::diagnostic_device_class(
            device.reference.provider_name, device.compute_major,
            device.compute_minor);
        report.backend_version = first.backend_version;
        report.configuration_fingerprint = first.configuration_fingerprint;
        report.execution_profile = keysearcher::diagnostic_execution_profile(
            device.reference.provider_name);
        report.maximum_device_allocation_bytes =
            keysearcher::diagnostic_maximum_device_allocation_bytes(
                device.reference.provider_name);
        report.first_run = first.report;
        report.first_run_duration_ms = first.duration_ms;
        if (first.report) {
            report.status = "pass";
            report.repeatability = "not_repeated_first_run_passed";
            log.status(device.display_name,
                       "Field-diagnostic conformance checks passed.");
        } else {
            passed = false;
            report.status = "fail";
            report.failed_stage = first.failed_stage;
            report.failure_class =
                classify_field_diagnostic_failure(first);
            report.error_chain = first.errors;
            log.warning(device.display_name,
                        "The first field-diagnostic run failed; repeating it "
                        "with a fresh backend to determine repeatability.");
            keysearcher::DelayedProgress repeated_progress(
                log, device.display_name,
                "Repeated field-diagnostic conformance checks");
            const DiagnosticAttempt repeated =
                run_field_diagnostic_attempt(executor, gpu_providers);
            repeated_progress.complete();
            report.repeated_run = repeated.report;
            report.repeated_run_duration_ms = repeated.duration_ms;
            report.error_chain.insert(report.error_chain.end(),
                                      repeated.errors.begin(),
                                      repeated.errors.end());
            report.repeatability = repeated.report
                ? "not_reproduced_on_fresh_backend"
                : "reproduced_on_fresh_backend";
            log.warning(device.display_name,
                        repeated.report
                            ? "The failure did not recur; both attempts are "
                              "recorded in the bundle."
                            : "The failure recurred and is recorded in the "
                              "bundle.");
        }
        bundle.executors.push_back(std::move(report));
    }
    if (selected_count == 0U) {
        passed = false;
        log.warning("No compatible GPU was available for field diagnostics.");
        bundle.discovery_diagnostics.push_back(
            options.executor_selection.gpu_ids.empty()
                ? "no compatible GPU was discovered"
                : "a requested GPU was not discovered");
    } else if (!options.executor_selection.gpu_ids.empty() &&
               selected_count != options.executor_selection.gpu_ids.size()) {
        passed = false;
        bundle.discovery_diagnostics.push_back(
            "one or more requested GPUs were not discovered");
    }

    bundle.status = passed ? "pass" : "fail";
    const std::string document =
        keysearcher::serialize_field_diagnostic_bundle(bundle) + "\n";
    keysearcher::platform::write_private_file_exclusive(
        options.diagnostic_bundle_path, document);
    log.status("Wrote field diagnostic bundle to " +
               options.diagnostic_bundle_path.string() + ".");
    log.warning(
        "Privacy warning: review it before sharing. If present, the node UUID "
        "links the report to server-side activity; the bundle is not uploaded "
        "automatically.");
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
    keysearcher::OperatorLog* log;
    std::optional<keysearcher::NodeIdentity> shared_node;
    bool register_only;
    bool once;
};

bool wait_for_work_or_shutdown()
{
    constexpr unsigned kWaitIntervals = 150U;
    constexpr auto kWaitInterval = std::chrono::milliseconds(200);
    for (unsigned interval = 0U; interval < kWaitIntervals; ++interval) {
        if (keysearcher::platform::shutdown_request() !=
            keysearcher::platform::ShutdownRequest::none) {
            return false;
        }
        std::this_thread::sleep_for(kWaitInterval);
    }
    return true;
}

void report_shutdown_complete(keysearcher::OperatorLog& log)
{
    if (keysearcher::platform::shutdown_request() !=
        keysearcher::platform::ShutdownRequest::none) {
        log.status("Shutdown complete.");
    }
}

bool run_executor(const ExecutorRun& run)
{
    keysearcher::OperatorLog& log = *run.log;
    const std::string& context = run.presentation.display_name;
    report_startup_diagnostic(log, run.executor, run.presentation);
    if (run.executor.backend_kind == keysearcher::BackendKind::cpu) {
        keysearcher::platform::apply_cpu_priority(
            run.executor.cpu_idle_priority);
    }
    const std::unique_ptr<keysearcher::SearchBackend> backend =
        make_backend(run.executor, *run.gpu_providers);
    report_fpga_telemetry(log, run.executor, run.presentation, *backend);
    const unsigned diagnostic_steps =
        keysearcher::kBackendSmokeSelfTestVectorCount +
        (run.executor.backend_kind == keysearcher::BackendKind::gpu
             ? keysearcher::kBackendRandomizedSelfTestVectorCount
             : 0U);
    keysearcher::DelayedProgress diagnostic_progress(
        log, context, "Startup diagnostics");
    const keysearcher::BackendSelfTestReport self_test =
        keysearcher::run_backend_self_test(
            *backend,
            SelfTestProgressObserver(
                diagnostic_progress, 0U,
                keysearcher::kBackendSmokeSelfTestVectorCount,
                diagnostic_steps));
    const std::optional<keysearcher::BackendSelfTestReport>
        randomized_self_test = qualify_gpu_backend(
            run.executor, *backend,
            SelfTestProgressObserver(
                diagnostic_progress,
                keysearcher::kBackendSmokeSelfTestVectorCount,
                keysearcher::kBackendRandomizedSelfTestVectorCount,
                diagnostic_steps));
    diagnostic_progress.complete();
    log.status(context, self_test_summary(run.presentation.stable_id, *backend,
                                          self_test));
    if (randomized_self_test) {
        log.status(context,
                   randomized_self_test_summary(*randomized_self_test));
    }
    std::optional<std::uint64_t> measured_rate;
    if (run.executor.backend_kind == keysearcher::BackendKind::cpu) {
        measured_rate = benchmark_backend(
            log, context, *backend, run.presentation.display_name);
        const keysearcher::CpuAdmissionDecision admission =
            keysearcher::evaluate_cpu_admission(
                *measured_rate, run.executor.minimum_rate,
                run.executor.required);
        if (admission != keysearcher::CpuAdmissionDecision::admit) {
            const std::string reason =
                "CPU benchmark " + format_count(*measured_rate) +
                " candidates/s across " +
                std::to_string(run.executor.cpu_threads) +
                " configured thread(s) is below the aggregate minimum " +
                format_count(run.executor.minimum_rate) + " candidates/s";
            if (admission == keysearcher::CpuAdmissionDecision::reject) {
                throw std::runtime_error(reason);
            }
            log.status(context, "Skipping CPU executor: " + reason + ".");
            return false;
        }
    }
    keysearcher::WorkerState state(run.state_path);
    const keysearcher::WorkerIdentity identity =
        load_or_create_identity(state, backend->kind(), run.shared_node);
    Worker worker(run.server, identity, state, *backend, log, context);
    try {
        worker.register_worker();
        log.status(context, "Registered node " + identity.node_id +
                                ", executor " + identity.executor_id + ".");
        if (!run.register_only) {
            const bool benchmark_replayed = worker.replay_deferred_reports();
            if (!benchmark_replayed) {
                worker.report_benchmark(
                    run.presentation.display_name, measured_rate);
            }
            for (;;) {
                if (keysearcher::platform::shutdown_request() !=
                    keysearcher::platform::ShutdownRequest::none) {
                    break;
                }
                const Worker::AssignmentResult result = worker.run_assignment();
                if (result == Worker::AssignmentResult::abandoned || run.once ||
                    keysearcher::platform::shutdown_request() !=
                        keysearcher::platform::ShutdownRequest::none) {
                    break;
                }
                if (result == Worker::AssignmentResult::no_work &&
                    !wait_for_work_or_shutdown()) {
                    break;
                }
            }
        }
    } catch (const IdleShutdown&) {
        // A signal while no assignment is computing is a successful, normal
        // drain even if the control plane happens to be unavailable.
    }
    return true;
}

void print_help(std::ostream& output)
{
    output <<
        "Usage: keysearcher_worker [OPTIONS]\n"
        "\n"
        "Join the public key-search campaign. With no options, Keysearcher uses\n"
        "the public server, an idle-priority CPU executor and every compatible\n"
        "GPU it discovers.\n"
        "\n"
        "Common options:\n"
        "  --help                         Show this help and exit\n"
        "  --version                      Show the version and exit\n"
        "  --server URL                   Control-plane server\n"
        "  --state-dir DIRECTORY          Private node and executor state\n"
        "  --state FILE                   Legacy single-executor state file\n"
        "  --once                         Process at most one work response\n"
        "  --register-only                Register without requesting work\n"
        "\n"
        "Executor selection:\n"
        "  --backend cpu,cuda,fpga        Explicit legacy backend selection\n"
        "  --no-gpus                      Disable GPU discovery\n"
        "  --gpus auto                    Use every compatible GPU\n"
        "  --gpu STABLE-ID                Require one named GPU; repeatable\n"
        "  --require-gpu                  Fail if no selected GPU is available\n"
        "  --fpga NAME=uart:/DEVICE       Add a named FPGA executor\n"
        "  --cpu-threads N                CPU search thread count (1..256)\n"
        "  --cpu-priority idle|normal     CPU scheduling priority\n"
        "  --cpu-min-rate N               Minimum aggregate candidates/s\n"
        "  --list-devices                 List discovered devices and exit\n"
        "\n"
        "Diagnostics:\n"
        "  --self-test                    Run human-readable offline tests\n"
        "  --self-test-json               Emit offline test JSON\n"
        "\n"
        "See https://github.com/philpem/keysearcher for advanced qualification\n"
        "and field-diagnostic options.\n";
}

bool handle_information_request(int argc, char** argv)
{
    if (argc != 2) {
        return false;
    }
    const std::string_view argument = argv[1];
    if (argument == "--help") {
        print_help(std::cout);
        return true;
    }
    if (argument == "--version") {
        std::cout << "Keysearcher " << kWorkerVersion << '\n';
        return true;
    }
    return false;
}

void report_campaign_configuration(keysearcher::OperatorLog& log,
                                   const Options& options,
                                   std::size_t executor_count)
{
    log.status("Server: " + options.server);
    const std::filesystem::path& state_location = options.state_path.empty()
        ? options.state_directory
        : options.state_path;
    log.status("State: " + state_location.string());
    log.status("Selected " + std::to_string(executor_count) + " executor" +
               (executor_count == 1U ? "." : "s."));
}

std::string gpu_discovery_message(std::string_view detail)
{
    if (detail.find("CUDA driver version is insufficient") !=
        std::string_view::npos) {
        return "CUDA is installed, but the NVIDIA driver is too old for this "
               "Keysearcher build. Update the driver or use CPU-only mode; "
               "continuing without CUDA devices. Details: " +
               std::string(detail);
    }
    return "An optional GPU provider could not be used; continuing discovery "
           "with the remaining devices. Details: " + std::string(detail);
}

}  // namespace

int main(int argc, char** argv)
{
    if (handle_information_request(argc, argv)) {
        return EXIT_SUCCESS;
    }
    keysearcher::OperatorLog log(std::cerr);
    // Standard error keeps the startup identity visible without corrupting
    // JSON reports and other machine-readable standard-output modes.
    log.status("Keysearcher " + std::string(kWorkerVersion) +
               " -- <https://github.com/philpem/keysearcher>"
               " -- <https://keysearcher.philpem.me.uk>");
    log.status("(C) 2026 Phil Pemberton <philpem@philpem.me.uk>. GPLv3.");
    try {
        const Options options = parse_options(argc, argv);
        /* Explicit CPU/FPGA-only campaign runs must not initialise unrelated
         * GPU runtimes. Device listing and GPU diagnostics still discover all
         * providers because discovery is the purpose of those modes. */
        const bool discover_gpus = options.executor_selection.enable_gpus ||
                                   options.list_devices ||
                                   !options.diagnostic_bundle_path.empty();
        keysearcher::GpuProviderRegistry gpu_providers = discover_gpus
            ? discover_gpu_providers()
            : keysearcher::GpuProviderRegistry::from_builtin({});
        for (const std::string& warning : gpu_providers.warnings()) {
            log.warning("GPU discovery: " + gpu_discovery_message(warning));
        }
        const std::vector<keysearcher::DiscoveredGpu>& discovered_gpus =
            gpu_providers.devices();
        if (options.list_devices) {
            std::cout << "ID\tPROVIDER\tDEVICE\n"
                      << "cpu\tcpu\tHost CPU\n";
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
        if (!options.diagnostic_bundle_path.empty()) {
            return run_field_diagnostics(
                       log, options, discovered_gpus, gpu_providers)
                       ? EXIT_SUCCESS
                       : EXIT_FAILURE;
        }
        const std::vector<keysearcher::ExecutorSpec> executor_specs =
            keysearcher::resolve_executor_specs(
                options.executor_selection, discovered_gpus, options.cpu_threads,
                options.cpu_idle_priority);
        if (options.offline_test != OfflineTestMode::none) {
            return run_offline_self_tests(
                       log, executor_specs, discovered_gpus, gpu_providers,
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
        keysearcher::platform::install_shutdown_handlers();
        report_campaign_configuration(log, options, executor_specs.size());

        if (!options.state_path.empty()) {
            const bool admitted = run_executor(ExecutorRun{
                options.server,
                options.state_path,
                executor_specs.front(),
                describe_executor(executor_specs.front(), discovered_gpus),
                &gpu_providers,
                &log,
                std::nullopt,
                options.register_only,
                options.once,
            });
            report_shutdown_complete(log);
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
                &log,
                node,
                options.register_only,
                options.once,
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
                log.error(executor_specs[index].instance_name, error.what());
            }
        }
        if (!failed && admitted == 0U) {
            log.error("No executor met its admission requirements.");
            failed = true;
        }
        report_shutdown_complete(log);
        return failed ? EXIT_FAILURE : EXIT_SUCCESS;
    } catch (const std::exception& error) {
        log.error(error.what());
        return EXIT_FAILURE;
    }
}
