/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host launch limits shared by optional GPU providers and privacy-safe field
 * diagnostics. Keeping these values here prevents a diagnostic bundle from
 * describing different launch geometry from the implementation it diagnoses.
 */
#ifndef KEYSEARCHER_GPU_EXECUTION_PROFILES_HPP
#define KEYSEARCHER_GPU_EXECUTION_PROFILES_HPP

#include <cstddef>
#include <cstdint>

namespace keysearcher::gpu {

struct ExecutionProfile {
    std::uint32_t work_group_size;
    std::uint64_t maximum_work_records;
    std::uint64_t maximum_candidates;
};

inline constexpr ExecutionProfile kHipExecutionProfile{
    128U, 8192U, UINT64_C(1) << 22U};

inline constexpr ExecutionProfile kSyclExecutionProfile{
    128U, 1024U, UINT64_C(1024) * UINT64_C(128) * UINT64_C(32)};

inline constexpr ExecutionProfile kMetalExecutionProfile{
    128U, 512U, UINT64_C(512) * UINT64_C(128) * UINT64_C(32)};

}  // namespace keysearcher::gpu

#endif
