/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * HIP primitive adapter for the provider-neutral CMD05 bitslice core. HIP
 * owns the device syntax; the cipher implementation remains in src/gpu.
 */
#pragma once

#include <cstdint>

#define KEYSEARCHER_HIP_TERNARY_INLINE __host__ __device__ __forceinline__
#include "ternary.hpp"
#undef KEYSEARCHER_HIP_TERNARY_INLINE

namespace keysearcher::hip_provider {

struct HipBitslicePrimitive {
    using Word = std::uint32_t;
    static constexpr bool kTernaryIsNative = false;

    template <std::uint8_t TruthTable>
    __device__ __forceinline__ static Word ternary(
        Word input2, Word input1, Word input0)
    {
        /* Sum-of-products is intentionally portable across AMD architectures.
         * Architecture-specific instructions can replace it only after
         * measured equivalence and performance evidence. */
        return portable_ternary<TruthTable>(input2, input1, input0);
    }
};

}  // namespace keysearcher::hip_provider

#define KEYSEARCHER_GPU_DEVICE_INLINE __device__ __forceinline__
#define KEYSEARCHER_GPU_UNROLL _Pragma("unroll")
#define KEYSEARCHER_GPU_NO_UNROLL _Pragma("unroll 1")
#include "../../src/gpu/bitslice_core.hpp"
#undef KEYSEARCHER_GPU_NO_UNROLL
#undef KEYSEARCHER_GPU_UNROLL
#undef KEYSEARCHER_GPU_DEVICE_INLINE

namespace keysearcher::hip_provider {

using HipBitsliceCore = gpu::BitsliceCore<HipBitslicePrimitive>;

}  // namespace keysearcher::hip_provider
