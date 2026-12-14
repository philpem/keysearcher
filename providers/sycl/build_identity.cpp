/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Revision-dependent portion of the SYCL provider. The standalone CMake build
 * defines KEYSEARCHER_SYCL_PROVIDER_BUILD for this source file only.
 */
#include "build_identity.hpp"

#ifndef KEYSEARCHER_SYCL_PROVIDER_BUILD
#error "KEYSEARCHER_SYCL_PROVIDER_BUILD must identify the provider source"
#endif

namespace keysearcher::sycl_provider {

std::string_view provider_build_id() noexcept
{
    return KEYSEARCHER_SYCL_PROVIDER_BUILD;
}

}  // namespace keysearcher::sycl_provider
