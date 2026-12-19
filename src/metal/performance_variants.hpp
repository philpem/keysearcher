/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Metal launch policies exposed only to offline performance capture. Campaign
 * construction always uses kProductionVariant. Each experiment changes one
 * host or pipeline decision so balanced measurements can attribute a result.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace keysearcher::metal_backend {

/* Sum 127 produces one 128^3-candidate fibre. The canonical scheduler splits
 * it into exactly 512 records, making batch capacities below 512 observable. */
inline constexpr std::uint16_t kPerformanceBenchmarkSum = 127U;
inline constexpr std::uint64_t kPerformanceBenchmarkCandidates =
    UINT64_C(2097152);
inline constexpr std::uint32_t kPerformanceBenchmarkWorkRecords = 512U;

enum class KernelInputs {
    thread_local_copy,
    constant_views,
};

enum class KeyPlaneStorage {
    thread_private,
    threadgroup_row_major,
};

enum class RoundStateStorage {
    baseline,
    compact,
};

inline constexpr std::size_t kKeyPlaneCount = 56U;
inline constexpr std::size_t kThreadgroupKeyPlaneBytes =
    128U * kKeyPlaneCount * sizeof(std::uint32_t);

struct PerformanceVariant {
    std::string_view id;
    std::string_view display_name;
    std::size_t work_capacity;
    std::uint32_t thread_group_size;
    std::optional<std::uint32_t> pipeline_maximum_threads;
    KernelInputs kernel_inputs;
    KeyPlaneStorage key_plane_storage;
    RoundStateStorage round_state_storage;
    bool production;
};

inline constexpr PerformanceVariant kProductionVariant{
    "production-wg128-batch512",
    "Production, work-group 128, batch 512",
    512U,
    128U,
    std::nullopt,
    KernelInputs::thread_local_copy,
    KeyPlaneStorage::thread_private,
    RoundStateStorage::baseline,
    true,
};

/* Keep the matrix small enough for physical qualification. The supplied M1
 * sweep already rejected batches above 512; lower capacities quantify launch
 * overhead, while work-group and pipeline-bound entries target occupancy. */
inline constexpr std::array<PerformanceVariant, 9U> kPerformanceVariants{{
    kProductionVariant,
    {"pipeline-max128", "Pipeline maximum 128, work-group 128",
     512U, 128U, 128U, KernelInputs::thread_local_copy,
     KeyPlaneStorage::thread_private, RoundStateStorage::baseline, false},
    {"wg32", "Work-group 32", 512U, 32U, std::nullopt,
     KernelInputs::thread_local_copy, KeyPlaneStorage::thread_private,
     RoundStateStorage::baseline, false},
    {"wg64", "Work-group 64", 512U, 64U, std::nullopt,
     KernelInputs::thread_local_copy, KeyPlaneStorage::thread_private,
     RoundStateStorage::baseline, false},
    {"batch128", "Work-group 128, batch 128", 128U, 128U, std::nullopt,
     KernelInputs::thread_local_copy, KeyPlaneStorage::thread_private,
     RoundStateStorage::baseline, false},
    {"batch256", "Work-group 128, batch 256", 256U, 128U, std::nullopt,
     KernelInputs::thread_local_copy, KeyPlaneStorage::thread_private,
     RoundStateStorage::baseline, false},
    {"constant-inputs", "Constant schedule and target views",
     512U, 128U, std::nullopt, KernelInputs::constant_views,
     KeyPlaneStorage::thread_private, RoundStateStorage::baseline, false},
    {"threadgroup-key-planes",
     "Row-major threadgroup key planes, work-group 128",
     512U, 128U, std::nullopt, KernelInputs::thread_local_copy,
     KeyPlaneStorage::threadgroup_row_major, RoundStateStorage::baseline, false},
    {"compact-round-state", "Compact round staging and output state",
     512U, 128U, std::nullopt, KernelInputs::thread_local_copy,
     KeyPlaneStorage::thread_private, RoundStateStorage::compact, false},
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

}  // namespace keysearcher::metal_backend
