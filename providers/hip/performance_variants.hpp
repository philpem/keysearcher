/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * HIP kernel variants exposed only to offline performance capture. Campaign
 * construction always uses kProductionKernel. Stable IDs let logs from
 * different devices and releases compare the same implementation choice.
 */
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace keysearcher::hip_provider {

enum class KernelVariant {
    production_row_major_wg128,
    row_major_wg128_launch_bounds,
    plane_major_wg64,
    plane_major_wg128,
    plane_major_wg256,
    plane_major_fixed_wg128_launch_bounds,
};

struct PerformanceVariant {
    KernelVariant kernel;
    std::string_view id;
    std::string_view display_name;
    std::uint32_t work_group_size;
    bool production;
};

inline constexpr KernelVariant kProductionKernel =
    KernelVariant::production_row_major_wg128;

inline constexpr std::array<PerformanceVariant, 6U> kPerformanceVariants{{
    {KernelVariant::production_row_major_wg128,
     "production-row-major-wg128", "Production row-major, work-group 128",
     128U, true},
    {KernelVariant::row_major_wg128_launch_bounds,
     "row-major-wg128-launch-bounds",
     "Row-major, fixed work-group 128 launch bounds", 128U, false},
    {KernelVariant::plane_major_wg64,
     "plane-major-wg64", "Plane-major LDS, work-group 64", 64U, false},
    {KernelVariant::plane_major_wg128,
     "plane-major-wg128", "Plane-major LDS, work-group 128", 128U, false},
    {KernelVariant::plane_major_wg256,
     "plane-major-wg256", "Plane-major LDS, work-group 256", 256U, false},
    {KernelVariant::plane_major_fixed_wg128_launch_bounds,
     "plane-major-fixed-wg128-launch-bounds",
     "Fixed plane-major LDS, work-group 128 launch bounds", 128U, false},
}};

inline std::optional<PerformanceVariant> find_performance_variant(
    std::string_view id)
{
    for (const PerformanceVariant& variant : kPerformanceVariants) {
        if (variant.id == id) {
            return variant;
        }
    }
    return std::nullopt;
}

}  // namespace keysearcher::hip_provider
