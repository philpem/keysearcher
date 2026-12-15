/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Bounded libcurl transport for durable worker protocol requests. A fresh easy
 * handle and response buffer are used for every retry attempt.
 */
#include "worker_http.hpp"

#include "http_retry.hpp"
#include "http_tls.hpp"
#include "worker_identity.hpp"

#include <curl/curl.h>

#include <chrono>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace keysearcher::worker {
namespace {

constexpr std::size_t kMaximumResponseBytes = 64U * 1024U;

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

}  // namespace

CurlRuntime::CurlRuntime()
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

CurlRuntime::~CurlRuntime()
{
    curl_global_cleanup();
}

class HttpClient::Impl {
public:
    Impl(std::string server, keysearcher::WorkerIdentity identity,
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


HttpClient::HttpClient(std::string server, WorkerIdentity identity,
                       WorkerState& state, OperatorLog& log,
                       std::string context)
    : impl_(std::make_unique<Impl>(
          std::move(server), std::move(identity), state, log,
          std::move(context)))
{
}

HttpClient::~HttpClient() = default;

HttpResponse HttpClient::post(
    std::string_view operation, std::string_view path, std::string_view body,
    bool authenticate, bool single_attempt) const
{
    return impl_->post(operation, path, body, authenticate, single_attempt);
}

HttpResponse HttpClient::post_before_shutdown(
    std::string_view operation, std::string_view path,
    std::string_view body) const
{
    return impl_->post_before_shutdown(operation, path, body);
}

HttpResponse HttpClient::put(
    std::string_view operation, std::string_view path, std::string_view body,
    bool single_attempt) const
{
    return impl_->put(operation, path, body, single_attempt);
}

HttpResponse HttpClient::get(
    std::string_view operation, std::string_view path,
    bool single_attempt) const
{
    return impl_->get(operation, path, single_attempt);
}

HttpResponse HttpClient::replay(
    const PendingRequest& request, bool single_attempt) const
{
    return impl_->replay(request, single_attempt);
}

namespace {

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

}  // namespace

void require_status(const HttpResponse& response, long first, long second)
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


}  // namespace keysearcher::worker
