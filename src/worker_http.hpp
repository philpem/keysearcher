/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Authenticated HTTP transport used by campaign workers. Request identity,
 * retry limits, TLS policy and bounded response buffering are centralized here;
 * durable request records remain owned by WorkerState.
 */
#ifndef KEYSEARCHER_WORKER_HTTP_HPP
#define KEYSEARCHER_WORKER_HTTP_HPP

#include "operator_log.hpp"
#include "worker_state.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace keysearcher::worker {

struct HttpResponse {
    long status;
    std::string body;
    std::string operation;
};

class TransientHttpFailure : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class CurlRuntime {
public:
    CurlRuntime();
    ~CurlRuntime();

    CurlRuntime(const CurlRuntime&) = delete;
    CurlRuntime& operator=(const CurlRuntime&) = delete;
};

/* Authenticated protocol client bound to one durable executor identity. State
 * supplies stable idempotency keys and must outlive the client. */
class HttpClient {
public:
    HttpClient(std::string server, WorkerIdentity identity, WorkerState& state,
               OperatorLog& log, std::string context);
    ~HttpClient();

    HttpClient(const HttpClient&) = delete;
    HttpClient& operator=(const HttpClient&) = delete;

    HttpResponse post(std::string_view operation, std::string_view path,
                      std::string_view body, bool authenticate = true,
                      bool single_attempt = false) const;
    HttpResponse post_before_shutdown(
        std::string_view operation, std::string_view path,
        std::string_view body) const;
    HttpResponse put(std::string_view operation, std::string_view path,
                     std::string_view body, bool single_attempt = false) const;
    HttpResponse get(std::string_view operation, std::string_view path,
                     bool single_attempt = false) const;
    HttpResponse replay(const PendingRequest& request,
                        bool single_attempt) const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

/* Accept either expected status and otherwise throw a contextual protocol
 * error containing a bounded, single-line response excerpt. */
void require_status(const HttpResponse& response, long first, long second = -1);

}  // namespace keysearcher::worker

#endif
