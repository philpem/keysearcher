/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Stable provider configuration fingerprinting. The complete correctness-
 * relevant configuration class is hashed because the provider ABI's fixed
 * string field cannot hold the raw source revision, driver version, device
 * class and launch geometry. Unique device identity is deliberately excluded:
 * a hash of a UUID remains a stable identifier and would make server records
 * linkable.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace keysearcher::sycl_provider {

inline constexpr std::size_t kLocalDeviceUuidSize = 16U;

/* Local identity contains the unique UUID needed for stable operator
 * selection. non_unique_device_class() is the sole projection into
 * server-visible fingerprint data and deliberately discards that UUID. */
struct LocalDeviceIdentity {
    std::array<std::uint8_t, kLocalDeviceUuidSize> uuid;
    std::uint32_t vendor_id;
    std::uint32_t device_id;
};

struct NonUniqueDeviceClass {
    // Level Zero vendorId/deviceId identify a product class, not an adapter.
    std::uint32_t vendor_id;
    std::uint32_t device_id;
};

NonUniqueDeviceClass non_unique_device_class(
    const LocalDeviceIdentity& identity) noexcept;
std::array<std::uint8_t, 32> sha256(std::string_view input);
std::string configuration_fingerprint(std::string_view driver_version,
                                      NonUniqueDeviceClass device_class,
                                      std::uint32_t work_group_size,
                                      std::string_view kernel_variant =
                                          "slm-native59-round7-wg64-auto-grf");

}  // namespace keysearcher::sycl_provider
