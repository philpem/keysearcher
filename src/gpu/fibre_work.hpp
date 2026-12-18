/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-neutral fibre records shared by host scheduling and GPU kernels.
 * These are private implementation types, not part of the provider ABI. Their
 * fixed layouts are copied directly between host and device memory.
 */
#pragma once

#if !defined(__METAL_VERSION__)
#include <cstdint>
#include <type_traits>
#endif

namespace keysearcher {
namespace gpu {

#if defined(__METAL_VERSION__)
using FixedUInt8 = uchar;
using FixedUInt16 = ushort;
using FixedUInt32 = uint;
using FixedUInt64 = ulong;
#else
using FixedUInt8 = std::uint8_t;
using FixedUInt16 = std::uint16_t;
using FixedUInt32 = std::uint32_t;
using FixedUInt64 = std::uint64_t;
#endif

struct FibreWork {
    FixedUInt64 group;
    FixedUInt32 first_candidate;
    FixedUInt32 pair_offset[3];
    FixedUInt16 pair_count[3];
    FixedUInt16 candidate_count;
    FixedUInt8 middle_byte;
    FixedUInt8 first_round_output;
    FixedUInt8 reserved[6];
};

static_assert(sizeof(FibreWork) == 40, "unexpected FibreWork layout");
#if !defined(__METAL_VERSION__)
static_assert(std::is_standard_layout_v<FibreWork> &&
              std::is_trivially_copyable_v<FibreWork>,
              "FibreWork must be copied directly to device memory");
#endif

struct FibreMatch {
    FixedUInt64 group;
    FixedUInt32 candidate;
    FixedUInt8 key[7];
    FixedUInt8 reserved[5];
};

static_assert(sizeof(FibreMatch) == 24, "unexpected FibreMatch layout");
#if !defined(__METAL_VERSION__)
static_assert(std::is_standard_layout_v<FibreMatch> &&
              std::is_trivially_copyable_v<FibreMatch>,
              "FibreMatch must be copied directly from device memory");
#endif

/* An enum constant has no storage. This keeps the capacity usable as a
 * compile-time value in Metal, whose program-scope variables require an
 * explicit address space, without changing the host/device data contract. */
enum : FixedUInt64 { kFibreMatchCapacity = 4096 };

}  // namespace gpu
}  // namespace keysearcher
