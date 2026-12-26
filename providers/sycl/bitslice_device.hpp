/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * SYCL device primitive adapters for the provider-neutral word-bitsliced
 * CMD05 core. Both the optimised 59-gate composite S-box core (using the
 * shared factored ternary expressions in src/gpu/portable_ternary.hpp) and the
 * legacy 80-gate baseline comparator are instantiated here while Intel-specific
 * queue and launch mechanics stay in engine.cpp.
 */
#pragma once

#include <cstdint>

#define KEYSEARCHER_GPU_TERNARY_INLINE inline __attribute__((always_inline))
#include "../../src/gpu/portable_ternary.hpp"
#undef KEYSEARCHER_GPU_TERNARY_INLINE

#define KEYSEARCHER_GPU_FIRST_ROUND_INLINE inline __attribute__((always_inline))
#include "../../src/gpu/first_round_device.hpp"
#undef KEYSEARCHER_GPU_FIRST_ROUND_INLINE

namespace keysearcher::sycl_provider {

/* Optimised ordinary-SYCL primitive: uses factored Boolean forms from
 * src/gpu/portable_ternary.hpp (so Intel IGC folds 2-op tables directly into
 * hardware bfn instructions) and enables the 59-gate composite S-box networks. */
struct SyclNative59Primitive {
    using Word = std::uint32_t;
    static constexpr bool kTernaryIsNative = true;

    template <std::uint8_t TruthTable>
    static inline __attribute__((always_inline)) Word ternary(
        Word input2, Word input1, Word input0)
    {
        return gpu::portable_ternary<TruthTable>(input2, input1, input0);
    }
};

/* Legacy v0.8.4 comparator primitive: retains the 80-gate minterm expansion so
 * --gpu-performance-log can compare new variants directly against v0.8.4. */
struct SyclLegacy80Primitive {
    using Word = std::uint32_t;
    static constexpr bool kTernaryIsNative = false;

    template <std::uint8_t TruthTable>
    static inline __attribute__((always_inline)) Word ternary(
        Word input2, Word input1, Word input0)
    {
        Word result = 0U;
        if constexpr ((TruthTable & 0x01U) != 0U) {
            result |= ~input2 & ~input1 & ~input0;
        }
        if constexpr ((TruthTable & 0x02U) != 0U) {
            result |= ~input2 & ~input1 & input0;
        }
        if constexpr ((TruthTable & 0x04U) != 0U) {
            result |= ~input2 & input1 & ~input0;
        }
        if constexpr ((TruthTable & 0x08U) != 0U) {
            result |= ~input2 & input1 & input0;
        }
        if constexpr ((TruthTable & 0x10U) != 0U) {
            result |= input2 & ~input1 & ~input0;
        }
        if constexpr ((TruthTable & 0x20U) != 0U) {
            result |= input2 & ~input1 & input0;
        }
        if constexpr ((TruthTable & 0x40U) != 0U) {
            result |= input2 & input1 & ~input0;
        }
        if constexpr ((TruthTable & 0x80U) != 0U) {
            result |= input2 & input1 & input0;
        }
        return result;
    }
};

}  // namespace keysearcher::sycl_provider

#define KEYSEARCHER_GPU_DEVICE_INLINE inline __attribute__((always_inline))
#define KEYSEARCHER_GPU_UNROLL _Pragma("unroll")
#define KEYSEARCHER_GPU_NO_UNROLL _Pragma("unroll 1")
#include "../../src/gpu/bitslice_core.hpp"
#undef KEYSEARCHER_GPU_NO_UNROLL
#undef KEYSEARCHER_GPU_UNROLL
#undef KEYSEARCHER_GPU_DEVICE_INLINE

namespace keysearcher::sycl_provider {

using SyclNative59Core =
    gpu::BitsliceCore<SyclNative59Primitive, true, false>;
using SyclNative59CompactCore =
    gpu::BitsliceCore<SyclNative59Primitive, true, true>;
using SyclLegacyBitsliceCore =
    gpu::BitsliceCore<SyclLegacy80Primitive, false, false>;

}  // namespace keysearcher::sycl_provider
