/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * libcurl TLS backend validation. Windows releases require Schannel so trust
 * decisions use the native certificate store and servicing boundary. The
 * check is runtime evidence about the linked curl build, including when curl
 * itself is static and therefore invisible in the executable's DLL list.
 */
#include "http_tls.hpp"

#include <curl/curl.h>

#include <stdexcept>
#include <string>

namespace keysearcher::http_tls {

std::string_view backend_name()
{
    const curl_version_info_data* information =
        curl_version_info(CURLVERSION_NOW);
    if (information == nullptr || information->ssl_version == nullptr ||
        information->ssl_version[0] == '\0') {
        throw std::runtime_error("libcurl does not report a TLS backend");
    }
    return information->ssl_version;
}

void validate_backend()
{
#ifdef KEYSEARCHER_REQUIRE_SCHANNEL
    constexpr std::string_view required = "Schannel";
    const std::string_view actual = backend_name();
    if (actual.substr(0, required.size()) != required) {
        throw std::runtime_error(
            "Windows worker requires libcurl with Schannel, but found " +
            std::string(actual));
    }
#else
    static_cast<void>(backend_name());
#endif
}

}  // namespace keysearcher::http_tls
