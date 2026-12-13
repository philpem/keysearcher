/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Runtime validation for the TLS implementation behind libcurl. Release policy
 * can require one backend at compile time while the worker retains one HTTP
 * implementation and reports a useful startup error if packaging drifts.
 */
#ifndef KEYSEARCHER_HTTP_TLS_HPP
#define KEYSEARCHER_HTTP_TLS_HPP

#include <string_view>

namespace keysearcher::http_tls {

std::string_view backend_name();
void validate_backend();

}  // namespace keysearcher::http_tls

#endif
