/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Unit tests for the worker's HTTP retry boundary. They distinguish transient
 * network/server failures from permanent TLS, request and local-buffer errors,
 * and verify that exponential and Retry-After delays remain bounded.
 */
#include "http_retry.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>

namespace {

bool test_transport_classification()
{
    using keysearcher::http_retry::is_transient_transport_failure;
    if (!is_transient_transport_failure(CURLE_OPERATION_TIMEDOUT) ||
        !is_transient_transport_failure(CURLE_COULDNT_RESOLVE_HOST) ||
        !is_transient_transport_failure(CURLE_RECV_ERROR) ||
        is_transient_transport_failure(CURLE_PEER_FAILED_VERIFICATION) ||
        is_transient_transport_failure(CURLE_URL_MALFORMAT) ||
        is_transient_transport_failure(CURLE_WRITE_ERROR)) {
        std::cerr << "HTTP transport retry classification is incorrect\n";
        return false;
    }
    return true;
}

bool test_status_classification()
{
    using keysearcher::http_retry::is_transient_status;
    if (!is_transient_status(408) || !is_transient_status(425) ||
        !is_transient_status(429) || !is_transient_status(500) ||
        !is_transient_status(502) || !is_transient_status(503) ||
        !is_transient_status(504) || is_transient_status(400) ||
        is_transient_status(401) || is_transient_status(501)) {
        std::cerr << "HTTP status retry classification is incorrect\n";
        return false;
    }
    return true;
}

bool test_delay_bounds()
{
    using keysearcher::http_retry::delay;
    if (delay(0U, 0) != std::chrono::seconds(1) ||
        delay(1U, 0) != std::chrono::seconds(1) ||
        delay(2U, 0) != std::chrono::seconds(2) ||
        delay(3U, 0) != std::chrono::seconds(4) ||
        delay(1U, 12) != std::chrono::seconds(12) ||
        delay(1U, 300) != std::chrono::seconds(30)) {
        std::cerr << "HTTP retry delay or cap is incorrect\n";
        return false;
    }
    return true;
}

bool test_attempt_boundary()
{
    using keysearcher::http_retry::Action;
    using keysearcher::http_retry::action;
    using keysearcher::http_retry::kMaximumAttempts;
    if (action(1U, kMaximumAttempts, CURLE_OK, 503) != Action::retry ||
        action(kMaximumAttempts, kMaximumAttempts, CURLE_OK, 503) !=
            Action::return_response ||
        action(1U, kMaximumAttempts, CURLE_OK, 400) !=
            Action::return_response ||
        action(1U, kMaximumAttempts, CURLE_OPERATION_TIMEDOUT, 0) !=
            Action::retry ||
        action(kMaximumAttempts, kMaximumAttempts,
               CURLE_OPERATION_TIMEDOUT, 0) !=
            Action::fail_transport ||
        action(1U, kMaximumAttempts, CURLE_PEER_FAILED_VERIFICATION, 0) !=
            Action::fail_transport ||
        action(1U, 1U, CURLE_OPERATION_TIMEDOUT, 0) !=
            Action::fail_transport ||
        action(1U, 1U, CURLE_OK, 503) != Action::return_response) {
        std::cerr << "HTTP retry attempt boundary is incorrect\n";
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    if (!test_transport_classification() || !test_status_classification() ||
        !test_delay_bounds() || !test_attempt_boundary()) {
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher HTTP retry tests passed\n";
    return EXIT_SUCCESS;
}
