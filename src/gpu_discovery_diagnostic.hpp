/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Present provider discovery failures with the ownership boundary operators
 * need to diagnose them. The low-level loader retains exact paths and vendor
 * errors; this layer adds which runtime is packaged and which driver remains a
 * host responsibility without changing discovery or fallback policy.
 */
#ifndef KEYSEARCHER_GPU_DISCOVERY_DIAGNOSTIC_HPP
#define KEYSEARCHER_GPU_DISCOVERY_DIAGNOSTIC_HPP

#include <string>
#include <string_view>

namespace keysearcher::worker {

std::string gpu_discovery_message(std::string_view detail);

}  // namespace keysearcher::worker

#endif
