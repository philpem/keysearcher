/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Retry policy for outbound control-plane HTTP requests. This module decides
 * which transport failures and response statuses are transient, and computes
 * bounded delays. Request execution and durable idempotency ownership remain in
 * the worker so policy can be tested without making network requests.
 */
#ifndef KEYSEARCHER_HTTP_RETRY_HPP
#define KEYSEARCHER_HTTP_RETRY_HPP

#include <curl/curl.h>

#include <chrono>

namespace keysearcher::http_retry {

inline constexpr unsigned kMaximumAttempts = 4U;

enum class Action {
    // A successful or exhausted HTTP exchange is returned to the caller so it
    // can apply endpoint-specific status handling.
    return_response,
    // The identical request may be attempted again after a bounded delay.
    retry,
    // The transfer failed permanently, or exhausted its transport attempts.
    fail_transport,
};

bool is_transient_transport_failure(CURLcode result) noexcept;
bool is_transient_status(long status) noexcept;
Action action(unsigned attempt, unsigned maximum_attempts, CURLcode result,
              long status) noexcept;

// failed_attempt is one-based. Retry-After values are supplied by libcurl in
// seconds; zero means that the server did not provide a usable value.
std::chrono::seconds delay(unsigned failed_attempt,
                           curl_off_t retry_after_seconds) noexcept;

}  // namespace keysearcher::http_retry

#endif
