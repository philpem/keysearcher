/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-independent GPU device identity shared by discovery, executor
 * selection and backend construction. Provider metadata remains the source of
 * server-visible kinds such as cuda, hip and sycl; this representation only
 * identifies a device within the local provider registry.
 */
#ifndef KEYSEARCHER_GPU_DEVICE_HPP
#define KEYSEARCHER_GPU_DEVICE_HPP

#include <cstdint>
#include <string>

namespace keysearcher {

struct GpuDeviceReference {
    std::string provider_name;
    std::uint32_t provider_device_index;
};

inline bool operator==(const GpuDeviceReference& left,
                       const GpuDeviceReference& right)
{
    return left.provider_name == right.provider_name &&
           left.provider_device_index == right.provider_device_index;
}

struct DiscoveredGpu {
    GpuDeviceReference reference;
    std::string stable_id;
    std::string display_name;
    /* Coarse architecture numbers are deliberately non-unique and may be
     * included in a field diagnostic. Stable IDs and display names may not. */
    unsigned compute_major = 0U;
    unsigned compute_minor = 0U;
};

}  // namespace keysearcher

#endif
