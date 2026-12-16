/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable SYCL primitive for the provider-neutral word-bitsliced CMD05 core.
 * Intel-specific queue and launch mechanics remain in engine.cpp; this file
 * supplies only the 32-bit three-input Boolean operation required by the core.
 */
#pragma once

#include <cstdint>

namespace keysearcher::sycl_provider {

struct SyclBitslicePrimitive {
    using Word = std::uint32_t;
    static constexpr bool kTernaryIsNative = false;

    template <std::uint8_t TruthTable>
    static inline Word ternary(Word input2, Word input1, Word input0)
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

#define KEYSEARCHER_GPU_DEVICE_INLINE inline
#define KEYSEARCHER_GPU_UNROLL _Pragma("unroll")
#define KEYSEARCHER_GPU_NO_UNROLL _Pragma("unroll 1")
#include "../../src/gpu/bitslice_core.hpp"
#undef KEYSEARCHER_GPU_NO_UNROLL
#undef KEYSEARCHER_GPU_UNROLL
#undef KEYSEARCHER_GPU_DEVICE_INLINE

namespace keysearcher::sycl_provider {

using SyclBitsliceCore = gpu::BitsliceCore<SyclBitslicePrimitive>;

}  // namespace keysearcher::sycl_provider
