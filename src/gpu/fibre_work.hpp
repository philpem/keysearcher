/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-neutral fibre records shared by host scheduling and GPU kernels.
 * These are private implementation types, not part of the provider ABI. Their
 * fixed layouts are copied directly between host and device memory.
 */
#pragma once

#include <cstdint>
#include <type_traits>

namespace keysearcher::gpu {

struct FibreWork {
    std::uint64_t group;
    std::uint32_t first_candidate;
    std::uint32_t pair_offset[3];
    std::uint16_t pair_count[3];
    std::uint16_t candidate_count;
    std::uint8_t middle_byte;
    std::uint8_t first_round_output;
    std::uint8_t reserved[6];
};

static_assert(sizeof(FibreWork) == 40, "unexpected FibreWork layout");
static_assert(std::is_standard_layout_v<FibreWork> &&
              std::is_trivially_copyable_v<FibreWork>,
              "FibreWork must be copied directly to device memory");

struct FibreMatch {
    std::uint64_t group;
    std::uint32_t candidate;
    std::uint8_t key[7];
    std::uint8_t reserved[5];
};

static_assert(sizeof(FibreMatch) == 24, "unexpected FibreMatch layout");
static_assert(std::is_standard_layout_v<FibreMatch> &&
              std::is_trivially_copyable_v<FibreMatch>,
              "FibreMatch must be copied directly from device memory");

inline constexpr std::uint64_t kFibreMatchCapacity = 4096;

}  // namespace keysearcher::gpu
