/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Metal launch policies exposed only to offline performance capture. Campaign
 * construction always uses kProductionVariant. Each experiment isolates one
 * host, pipeline, or on-chip storage policy so balanced physical measurements
 * can attribute throughput changes across Apple7, Apple8, and Apple9+ GPUs.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace keysearcher::metal_backend {

/* Four contiguous sum-127 fibres (centre bytes 0..3) produce 4 * 128^3 =
 * 8,388,608 candidates across exactly 2,048 canonical work records, making
 * batch capacities of 512 (4 launches), 1,024 (2 launches), and 2,048 (1
 * launch) directly distinguishable while staying bounded on smaller M1 GPUs. */
inline constexpr std::uint16_t kPerformanceBenchmarkSum = 127U;
inline constexpr std::uint64_t kPerformanceBenchmarkGroupCount = 4U;
inline constexpr std::uint64_t kPerformanceBenchmarkCandidates =
    UINT64_C(8388608);
inline constexpr std::uint32_t kPerformanceBenchmarkWorkRecords = 2048U;

enum class ThreadgroupStorage {
    none,
    keys_row_major_wg128,
    keys_plane_major_wg64,
    keys_and_data_plane_wg64,
    keys_and_data_plane_wg32,
};

enum class RoundStateStorage {
    baseline,
    compact,
};

inline constexpr std::size_t kKeyPlaneCount = 56U;
inline constexpr std::size_t kDataPlaneCount = 64U;

constexpr std::size_t dynamic_threadgroup_memory_bytes(
    ThreadgroupStorage storage) noexcept
{
    constexpr std::size_t kWordBytes = sizeof(std::uint32_t);
    switch (storage) {
    case ThreadgroupStorage::none:
        return 0U;
    case ThreadgroupStorage::keys_row_major_wg128:
        return 128U * kKeyPlaneCount * kWordBytes;
    case ThreadgroupStorage::keys_plane_major_wg64:
        return 64U * kKeyPlaneCount * kWordBytes;
    case ThreadgroupStorage::keys_and_data_plane_wg64:
        return 64U * (kKeyPlaneCount + kDataPlaneCount) * kWordBytes;
    case ThreadgroupStorage::keys_and_data_plane_wg32:
        return 32U * (kKeyPlaneCount + kDataPlaneCount) * kWordBytes;
    }
    return 0U;
}

struct PerformanceVariant {
    std::string_view id;
    std::string_view display_name;
    std::size_t work_capacity;
    std::uint32_t thread_group_size;
    std::optional<std::uint32_t> pipeline_maximum_threads;
    ThreadgroupStorage threadgroup_storage;
    RoundStateStorage round_state_storage;
    bool production;
};

constexpr bool is_valid_storage_policy(
    const PerformanceVariant& variant) noexcept
{
    switch (variant.threadgroup_storage) {
    case ThreadgroupStorage::none:
        return true;
    case ThreadgroupStorage::keys_row_major_wg128:
        return variant.thread_group_size == 128U &&
               variant.round_state_storage == RoundStateStorage::baseline;
    case ThreadgroupStorage::keys_plane_major_wg64:
        return variant.thread_group_size == 64U &&
               variant.round_state_storage == RoundStateStorage::baseline;
    case ThreadgroupStorage::keys_and_data_plane_wg64:
        return variant.thread_group_size == 64U &&
               variant.round_state_storage == RoundStateStorage::compact;
    case ThreadgroupStorage::keys_and_data_plane_wg32:
        return variant.thread_group_size == 32U &&
               variant.round_state_storage == RoundStateStorage::compact;
    }
    return false;
}

inline constexpr PerformanceVariant kProductionVariant{
    "production-wg128-batch512",
    "Production, work-group 128, batch 512",
    512U,
    128U,
    std::nullopt,
    ThreadgroupStorage::none,
    RoundStateStorage::baseline,
    true,
};

/* Balanced offline matrix covering launch geometry, compiler thread-limit
 * hints, larger command-buffer batches, compact round state, and threadgroup
 * storage policies targeting Apple GPU's 128-register architectural limit. */
inline constexpr std::array<PerformanceVariant, 11U> kPerformanceVariants{{
    kProductionVariant,
    {"pipeline-max128", "Pipeline maximum 128, work-group 128",
     512U, 128U, 128U, ThreadgroupStorage::none,
     RoundStateStorage::baseline, false},
    {"wg32", "Work-group 32",
     512U, 32U, std::nullopt, ThreadgroupStorage::none,
     RoundStateStorage::baseline, false},
    {"wg64", "Work-group 64",
     512U, 64U, std::nullopt, ThreadgroupStorage::none,
     RoundStateStorage::baseline, false},
    {"batch1024", "Work-group 128, batch 1024",
     1024U, 128U, std::nullopt, ThreadgroupStorage::none,
     RoundStateStorage::baseline, false},
    {"batch2048", "Work-group 128, batch 2048",
     2048U, 128U, std::nullopt, ThreadgroupStorage::none,
     RoundStateStorage::baseline, false},
    {"compact-round-state", "Compact round staging and single round loop",
     512U, 128U, std::nullopt, ThreadgroupStorage::none,
     RoundStateStorage::compact, false},
    {"tg-keys-row-wg128", "Row-major threadgroup key planes, work-group 128",
     512U, 128U, std::nullopt, ThreadgroupStorage::keys_row_major_wg128,
     RoundStateStorage::baseline, false},
    {"tg-keys-plane-wg64", "Plane-major threadgroup key planes, work-group 64",
     512U, 64U, std::nullopt, ThreadgroupStorage::keys_plane_major_wg64,
     RoundStateStorage::baseline, false},
    {"tg-keys-data-plane-wg64",
     "Plane-major threadgroup keys and data, compact state, work-group 64",
     512U, 64U, 64U, ThreadgroupStorage::keys_and_data_plane_wg64,
     RoundStateStorage::compact, false},
    {"tg-keys-data-plane-wg32",
     "Plane-major threadgroup keys and data, compact state, work-group 32",
     512U, 32U, 32U, ThreadgroupStorage::keys_and_data_plane_wg32,
     RoundStateStorage::compact, false},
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
