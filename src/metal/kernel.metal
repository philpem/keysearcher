/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Apple GPU entry points for the shared word-bitsliced CMD05 core. One Metal
 * thread evaluates up to 32 candidates from a canonical FibreWork record. The
 * Apple7 and Apple8 entry points initially share identical mechanics so each
 * family can be qualified and tuned independently without copying the cipher.
 * Host code bounds the dispatch, clears match_count before each batch and
 * rejects any count beyond the fixed result capacity.
 */
#include <metal_stdlib>

#include "metal/ternary.hpp"

using namespace metal;

#define KEYSEARCHER_GPU_DEVICE_INLINE inline
#define KEYSEARCHER_GPU_UNROLL
#define KEYSEARCHER_GPU_NO_UNROLL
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

struct DevicePairChoices {
    device const gpu::FixedUInt16* values;

    gpu::FixedUInt16 operator[](uint index) const
    {
        return values[index];
    }
};

/* Metal requires pointer address spaces to be part of a function signature.
 * Wrapping constant buffers in an indexable value lets the provider-neutral
 * core read them directly without copying dynamically indexed arrays into
 * every thread's private storage. */
struct ConstantBytes {
    constant const gpu::FixedUInt8* values;

    gpu::FixedUInt8 operator[](uint index) const
    {
        return values[index];
    }
};

template <typename RoundRotations, typename RoundModes, typename Target>
static inline void search_thread_with_inputs(
    device const gpu::FibreWork* work,
    device const gpu::FixedUInt16* pair_choices,
    RoundRotations round_rotations,
    RoundModes round_modes,
    Target target,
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

    uint key_planes[56];
    uint data[8][8];
    const DevicePairChoices choices{pair_choices};
    uint active = MetalBitsliceCore::bitslice_load_fibre_group(
        item, choices, first_local, key_planes, data);
    active = MetalBitsliceCore::bitslice_finish_after_first_round(
        key_planes, data, active, true, round_rotations, round_modes, target);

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
        MetalBitsliceCore::bitslice_unpack_fibre_key(
            item, choices, first_local + lane, key);
        for (uint byte = 0U; byte < 7U; ++byte)
            match.key[byte] = key[byte];
        matches[slot] = match;
    }
}

static inline void search_thread(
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
    gpu::FixedUInt8 local_rotations[24];
    gpu::FixedUInt8 local_modes[24];
    gpu::FixedUInt8 local_target[8];
    for (uint round = 0U; round < 24U; ++round) {
        local_rotations[round] = round_rotations[round];
        local_modes[round] = round_modes[round];
    }
    for (uint byte = 0U; byte < 8U; ++byte)
        local_target[byte] = target[byte];
    search_thread_with_inputs(
        work, pair_choices, local_rotations, local_modes, local_target,
        match_count, matches, record_count, global_index);
}

static inline void search_thread_constant_inputs(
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
    search_thread_with_inputs(
        work, pair_choices, ConstantBytes{round_rotations},
        ConstantBytes{round_modes}, ConstantBytes{target}, match_count,
        matches, record_count, global_index);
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
    search_thread(work, pair_choices, round_rotations, round_modes, target,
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
    search_thread(work, pair_choices, round_rotations, round_modes, target,
                  match_count, matches, record_count, global_index);
}

extern "C" kernel void keysearcher_metal_search_apple7_constant_inputs(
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
    search_thread_constant_inputs(
        work, pair_choices, round_rotations, round_modes, target, match_count,
        matches, record_count, global_index);
}

extern "C" kernel void keysearcher_metal_search_apple8_constant_inputs(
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
    search_thread_constant_inputs(
        work, pair_choices, round_rotations, round_modes, target, match_count,
        matches, record_count, global_index);
}

}  // namespace metal_backend
}  // namespace keysearcher
