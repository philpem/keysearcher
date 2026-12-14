/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider build identity. Keeping the revision behind this function confines
 * revision-dependent compilation to one small translation unit; device kernels
 * remain reusable when packaging metadata changes without changing GPU code.
 */
#pragma once

#include <string_view>

namespace keysearcher::sycl_provider {

std::string_view provider_build_id() noexcept;

}  // namespace keysearcher::sycl_provider
