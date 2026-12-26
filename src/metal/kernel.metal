/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Apple GPU entry points for the shared word-bitsliced CMD05 core. A parallel
 * preparation kernel computes the round-23 output byte shared by each bounded
 * FibreWork record, and each search thread evaluates up to 32 candidates from
 * that record. Apple7 and Apple8+ expose distinct entry points so each family
 * can be qualified and tuned independently without copying the cipher.
 * Host code bounds the dispatch, clears match_count before each batch and
 * rejects any count beyond the fixed result capacity.
 */
#include <metal_stdlib>

#include "metal/first_round.hpp"
#include "metal/ternary.hpp"

using namespace metal;

/* Force inlining and explicit loop unrolling on the shared bitslice core.
 * Without full unrolling on the 31-bit Galois tap loops and staging loops,
 * dynamic indices defeat LLVM scalar replacement (SROA) and force the entire
 * BitslicedNlfState and staging matrices into thread-private stack memory.
 * Disabling unrolling on the 7-iteration NLF outer loop prevents code bloat. */
#define KEYSEARCHER_GPU_DEVICE_INLINE inline __attribute__((always_inline))
#define KEYSEARCHER_GPU_UNROLL _Pragma("clang loop unroll(full)")
#define KEYSEARCHER_GPU_NO_UNROLL _Pragma("clang loop unroll(disable)")
#include "gpu/bitslice_core.hpp"
#undef KEYSEARCHER_GPU_NO_UNROLL
#undef KEYSEARCHER_GPU_UNROLL
#undef KEYSEARCHER_GPU_DEVICE_INLINE

namespace keysearcher {
namespace metal_backend {

struct MetalBitslicePrimitive {
    using Word = uint;
    enum { kTernaryIsNative = false };

    template <gpu::FixedUInt8 TruthTable>
    static inline Word ternary(Word input2, Word input1, Word input0)
    {
        return ternary_expression<TruthTable>(input2, input1, input0);
    }
};

using MetalBitsliceCore = gpu::BitsliceCore<MetalBitslicePrimitive>;
using MetalCompactBitsliceCore =
    gpu::BitsliceCore<MetalBitslicePrimitive, false, true>;

/* Enum constants carry no storage, avoiding Metal's address-space requirement
 * for program-scope variables while retaining compile-time plane bounds. */
enum : uint {
    kKeyPlaneCount = 56U,
    kDataPlaneCount = 64U,
};

struct DevicePairChoices {
    device const gpu::FixedUInt16* values;

    inline gpu::FixedUInt16 operator[](uint index) const
    {
        return values[index];
    }
};

/* Metal requires pointer address spaces to be part of a function signature.
 * Wrapping constant buffers in an indexable value lets the provider-neutral
 * core read immutable schedule and target bytes directly from constant storage
 * without copying them into every thread's private stack. */
struct ConstantBytes {
    constant const gpu::FixedUInt8* values;

    inline gpu::FixedUInt8 operator[](uint index) const
    {
        return values[index];
    }
};

/* Plane-major threadgroup views give adjacent threads in a 32-lane simdgroup
 * adjacent 4-byte addresses for every plane access, avoiding the 8-way bank
 * conflicts of stride-56 row-major layouts. Each thread owns its own column
 * exclusively, so no threadgroup barrier is required. */
template <uint WorkGroupSize>
struct PlaneMajorKeyPlanes {
    threadgroup uint* base;

    inline threadgroup uint& operator[](uint plane) const
    {
        return base[plane * WorkGroupSize];
    }
};

template <uint WorkGroupSize>
struct PlaneMajorDataRow {
    threadgroup uint* base;

    inline threadgroup uint& operator[](uint bit) const
    {
        return base[bit * WorkGroupSize];
    }
};

template <uint WorkGroupSize>
struct PlaneMajorDataPlanes {
    threadgroup uint* base;

    inline PlaneMajorDataRow<WorkGroupSize> operator[](uint byte) const
    {
        return PlaneMajorDataRow<WorkGroupSize>{
            base + byte * 8U * WorkGroupSize};
    }
};

template <typename Core, typename KeyPlanes, typename DataPlanes>
static inline void search_thread_with_storage(
    device const gpu::FibreWork* work,
    device const gpu::FixedUInt16* pair_choices,
    KeyPlanes key_planes,
    DataPlanes data_planes,
    constant const gpu::FixedUInt8* round_rotations,
    constant const gpu::FixedUInt8* round_modes,
    constant const gpu::FixedUInt8* target,
    device atomic_uint* match_count,
    device gpu::FibreMatch* matches,
    uint record_count,
    uint global_index)
{
    constexpr uint kWorkItemsPerRecord = 128U;
    constexpr uint kCandidatesPerWorkItem = 32U;

    const uint record_index = global_index / kWorkItemsPerRecord;
    if (record_index >= record_count)
        return;

    const uint first_local =
        (global_index % kWorkItemsPerRecord) * kCandidatesPerWorkItem;
    const gpu::FibreWork item = work[record_index];
    if (first_local >= item.candidate_count)
        return;

    const DevicePairChoices choices{pair_choices};
    uint active = Core::bitslice_load_fibre_group(
        item, choices, first_local, key_planes, data_planes);
    active = Core::bitslice_finish_after_first_round(
        key_planes, data_planes, active, true,
        ConstantBytes{round_rotations}, ConstantBytes{round_modes},
        ConstantBytes{target});

    for (uint lane = 0U; lane < kCandidatesPerWorkItem; ++lane) {
        if ((active & (1U << lane)) == 0U)
            continue;

        const uint slot = atomic_fetch_add_explicit(
            match_count, 1U, memory_order_relaxed);
        if (slot >= static_cast<uint>(gpu::kFibreMatchCapacity))
            continue;

        gpu::FibreMatch match{};
        match.group = item.group;
        match.candidate = item.first_candidate + first_local + lane;
        gpu::FixedUInt8 key[7];
        Core::bitslice_unpack_fibre_key(
            item, choices, first_local + lane, key);
        for (uint byte = 0U; byte < 7U; ++byte)
            match.key[byte] = key[byte];
        matches[slot] = match;
    }
}

template <typename Core>
static inline void search_thread_private(
    device const gpu::FibreWork* work,
    device const gpu::FixedUInt16* pair_choices,
    constant const gpu::FixedUInt8* round_rotations,
    constant const gpu::FixedUInt8* round_modes,
    constant const gpu::FixedUInt8* target,
    device atomic_uint* match_count,
    device gpu::FibreMatch* matches,
    uint record_count,
    uint global_index)
{
    uint key_planes[kKeyPlaneCount];
    uint data[8][8];
    search_thread_with_storage<Core>(
        work, pair_choices, key_planes, data, round_rotations, round_modes,
        target, match_count, matches, record_count, global_index);
}

template <uint WorkGroupSize>
static inline void search_thread_tg_keys_and_data(
    device const gpu::FibreWork* work,
    device const gpu::FixedUInt16* pair_choices,
    constant const gpu::FixedUInt8* round_rotations,
    constant const gpu::FixedUInt8* round_modes,
    constant const gpu::FixedUInt8* target,
    device atomic_uint* match_count,
    device gpu::FibreMatch* matches,
    uint record_count,
    threadgroup uint* storage,
    uint global_index,
    uint threadgroup_index)
{
    PlaneMajorKeyPlanes<WorkGroupSize> key_planes{storage + threadgroup_index};
    PlaneMajorDataPlanes<WorkGroupSize> data_planes{
        storage + kKeyPlaneCount * WorkGroupSize + threadgroup_index};
    search_thread_with_storage<MetalCompactBitsliceCore>(
        work, pair_choices, key_planes, data_planes, round_rotations,
        round_modes, target, match_count, matches, record_count, global_index);
}

/* Compute the shared round-23 output byte for every work record in parallel
 * on the GPU. Every candidate in one canonical fibre shares the same pair sums
 * and centre byte, so the first pair choice from each bucket represents the
 * entire record. */
extern "C" kernel void keysearcher_metal_prepare(
    device gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant uint& record_count [[buffer(2)]],
    uint global_index [[thread_position_in_grid]])
{
    if (global_index >= record_count)
        return;

    const gpu::FibreWork item = work[global_index];
    const gpu::FixedUInt16 pair0 = pair_choices[item.pair_offset[0]];
    const gpu::FixedUInt16 pair1 = pair_choices[item.pair_offset[1]];
    const gpu::FixedUInt16 pair2 = pair_choices[item.pair_offset[2]];
    gpu::FixedUInt8 key[7];
    key[0] = static_cast<gpu::FixedUInt8>(pair0);
    key[6] = static_cast<gpu::FixedUInt8>(pair0 >> 8U);
    key[1] = static_cast<gpu::FixedUInt8>(pair1);
    key[5] = static_cast<gpu::FixedUInt8>(pair1 >> 8U);
    key[2] = static_cast<gpu::FixedUInt8>(pair2);
    key[4] = static_cast<gpu::FixedUInt8>(pair2 >> 8U);
    key[3] = item.middle_byte;
    work[global_index].first_round_output = scalar_first_round_output(key);
}

extern "C" kernel void keysearcher_metal_search_apple7(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    uint global_index [[thread_position_in_grid]])
{
    search_thread_private<MetalBitsliceCore>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, global_index);
}

extern "C" kernel void keysearcher_metal_search_apple8(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    uint global_index [[thread_position_in_grid]])
{
    search_thread_private<MetalBitsliceCore>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, global_index);
}

extern "C" kernel void keysearcher_metal_search_apple7_compact_state(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    uint global_index [[thread_position_in_grid]])
{
    search_thread_private<MetalCompactBitsliceCore>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, global_index);
}

extern "C" kernel void keysearcher_metal_search_apple8_compact_state(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    uint global_index [[thread_position_in_grid]])
{
    search_thread_private<MetalCompactBitsliceCore>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, global_index);
}

/* Row-major WG128 threadgroup key planes (28 KiB). */
extern "C" kernel void keysearcher_metal_search_apple7_threadgroup_keys(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* key_plane_storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    threadgroup uint* key_planes =
        key_plane_storage + threadgroup_index * kKeyPlaneCount;
    uint data[8][8];
    search_thread_with_storage<MetalBitsliceCore>(
        work, pair_choices, key_planes, data, round_rotations, round_modes,
        target, match_count, matches, record_count, global_index);
}

extern "C" kernel void keysearcher_metal_search_apple8_threadgroup_keys(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* key_plane_storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    threadgroup uint* key_planes =
        key_plane_storage + threadgroup_index * kKeyPlaneCount;
    uint data[8][8];
    search_thread_with_storage<MetalBitsliceCore>(
        work, pair_choices, key_planes, data, round_rotations, round_modes,
        target, match_count, matches, record_count, global_index);
}

/* Bank-conflict-free plane-major WG64 threadgroup key planes (14 KiB). */
extern "C" kernel void keysearcher_metal_search_apple7_tg_keys_plane_wg64(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* key_plane_storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    PlaneMajorKeyPlanes<64U> key_planes{key_plane_storage + threadgroup_index};
    uint data[8][8];
    search_thread_with_storage<MetalBitsliceCore>(
        work, pair_choices, key_planes, data, round_rotations, round_modes,
        target, match_count, matches, record_count, global_index);
}

extern "C" kernel void keysearcher_metal_search_apple8_tg_keys_plane_wg64(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* key_plane_storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    PlaneMajorKeyPlanes<64U> key_planes{key_plane_storage + threadgroup_index};
    uint data[8][8];
    search_thread_with_storage<MetalBitsliceCore>(
        work, pair_choices, key_planes, data, round_rotations, round_modes,
        target, match_count, matches, record_count, global_index);
}

/* Combined plane-major threadgroup key and data planes with compact round
 * state. Moving all 120 non-NLF words out of registers lets the ~100-word hot
 * NLF state fit inside Apple GPU's 128-GPR limit. WG64 uses 30 KiB; WG32 uses
 * 15 KiB so two threadgroups can share a 32 KiB threadgroup pool. */
extern "C" kernel void keysearcher_metal_search_apple7_tg_keys_data_wg64(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    search_thread_tg_keys_and_data<64U>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, storage, global_index,
        threadgroup_index);
}

extern "C" kernel void keysearcher_metal_search_apple8_tg_keys_data_wg64(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    search_thread_tg_keys_and_data<64U>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, storage, global_index,
        threadgroup_index);
}

extern "C" kernel void keysearcher_metal_search_apple7_tg_keys_data_wg32(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    search_thread_tg_keys_and_data<32U>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, storage, global_index,
        threadgroup_index);
}

extern "C" kernel void keysearcher_metal_search_apple8_tg_keys_data_wg32(
    device const gpu::FibreWork* work [[buffer(0)]],
    device const gpu::FixedUInt16* pair_choices [[buffer(1)]],
    constant const gpu::FixedUInt8* round_rotations [[buffer(2)]],
    constant const gpu::FixedUInt8* round_modes [[buffer(3)]],
    constant const gpu::FixedUInt8* target [[buffer(4)]],
    device atomic_uint* match_count [[buffer(5)]],
    device gpu::FibreMatch* matches [[buffer(6)]],
    constant uint& record_count [[buffer(7)]],
    threadgroup uint* storage [[threadgroup(0)]],
    uint global_index [[thread_position_in_grid]],
    uint threadgroup_index [[thread_index_in_threadgroup]])
{
    search_thread_tg_keys_and_data<32U>(
        work, pair_choices, round_rotations, round_modes, target,
        match_count, matches, record_count, storage, global_index,
        threadgroup_index);
}

}  // namespace metal_backend
}  // namespace keysearcher
