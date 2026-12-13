/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Stable provider configuration fingerprinting. The complete correctness-
 * relevant configuration class is hashed because the provider ABI's fixed
 * string field cannot hold the raw driver version, device class and launch
 * geometry. Unique device identity is deliberately excluded: a hash of a UUID
 * remains a stable identifier and would make server records linkable.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace keysearcher::sycl_provider {

std::array<std::uint8_t, 32> sha256(std::string_view input);
std::string configuration_fingerprint(std::string_view driver_version,
                                      std::string_view device_class,
                                      std::uint32_t work_group_size);

}  // namespace keysearcher::sycl_provider
