/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Pure AMD device identity policy. A hardware UUID is preferred because it
 * survives runtime enumeration changes. PCI coordinates are the fallback for
 * older runtime/device combinations which report an all-zero UUID.
 */
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace keysearcher::hip_provider {

inline std::string device_stable_id(
    const std::array<std::uint8_t, 16U>& uuid, std::uint32_t pci_domain,
    std::uint32_t pci_bus, std::uint32_t pci_device)
{
    bool has_uuid = false;
    for (const std::uint8_t value : uuid) {
        has_uuid = has_uuid || value != 0U;
    }
    if (has_uuid) {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string result = "hip-";
        result.reserve(4U + uuid.size() * 2U);
        for (const std::uint8_t value : uuid) {
            result.push_back(kHex[value >> 4U]);
            result.push_back(kHex[value & 0x0FU]);
        }
        return result;
    }

    std::array<char, 64U> text{};
    const int length = std::snprintf(
        text.data(), text.size(), "hip-pci-%04x-%02x-%02x", pci_domain,
        pci_bus, pci_device);
    if (length < 0 || static_cast<std::size_t>(length) >= text.size()) {
        throw std::runtime_error("HIP PCI identity exceeds internal capacity");
    }
    return text.data();
}

}  // namespace keysearcher::hip_provider
