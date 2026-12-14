/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Bounded HTTP retry classification and delay calculation. Only failures that
 * can plausibly recover without changing the request are retried. TLS identity,
 * malformed request and local response-buffer failures deliberately remain
 * fatal because another identical attempt cannot correct them.
 */
#include "http_retry.hpp"

#include <algorithm>
#include <cstdint>

namespace keysearcher::http_retry {
namespace {

constexpr std::chrono::seconds kMaximumDelay{30};

}  // namespace

bool is_transient_transport_failure(CURLcode result) noexcept
{
    switch (result) {
    case CURLE_COULDNT_RESOLVE_PROXY:
    case CURLE_COULDNT_RESOLVE_HOST:
    case CURLE_COULDNT_CONNECT:
    case CURLE_PARTIAL_FILE:
    case CURLE_OPERATION_TIMEDOUT:
    case CURLE_SSL_CONNECT_ERROR:
    case CURLE_SEND_ERROR:
    case CURLE_RECV_ERROR:
    case CURLE_GOT_NOTHING:
    case CURLE_HTTP2:
    case CURLE_HTTP2_STREAM:
    case CURLE_AGAIN:
        return true;
    default:
        return false;
    }
}

bool is_transient_status(long status) noexcept
{
    switch (status) {
    case 408:
    case 425:
    case 429:
    case 500:
    case 502:
    case 503:
    case 504:
        return true;
    default:
        return false;
    }
}

Action action(unsigned attempt, unsigned maximum_attempts, CURLcode result,
              long status) noexcept
{
    if (result == CURLE_OK) {
        if (attempt < maximum_attempts && is_transient_status(status)) {
            return Action::retry;
        }
        return Action::return_response;
    }
    if (attempt < maximum_attempts &&
        is_transient_transport_failure(result)) {
        return Action::retry;
    }
    return Action::fail_transport;
}

std::chrono::seconds delay(unsigned failed_attempt,
                           curl_off_t retry_after_seconds) noexcept
{
    if (retry_after_seconds > 0) {
        const auto requested = std::chrono::seconds(
            std::min<curl_off_t>(retry_after_seconds, kMaximumDelay.count()));
        return requested;
    }

    const unsigned bounded_attempt =
        std::max(1U, std::min(failed_attempt, kMaximumAttempts));
    const std::uint64_t seconds = std::uint64_t{1U} << (bounded_attempt - 1U);
    return std::min(std::chrono::seconds(seconds), kMaximumDelay);
}

}  // namespace keysearcher::http_retry
