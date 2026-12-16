/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * NVIDIA device primitive for the provider-neutral word-bitsliced CMD05 core.
 * CUDA-specific syntax is confined to this adapter and the kernel launch file.
 */
#pragma once

#include <cstdint>

namespace keysearcher::cuda {

struct CudaBitslicePrimitive {
    using Word = std::uint32_t;
    static constexpr bool kTernaryIsNative = true;

    template <std::uint8_t TruthTable>
    __device__ __forceinline__ static Word ternary(
        Word input2, Word input1, Word input0)
    {
        Word result;
        asm("lop3.b32 %0, %1, %2, %3, %4;"
            : "=r"(result)
            : "r"(input2), "r"(input1), "r"(input0), "n"(TruthTable));
        return result;
    }
};

}  // namespace keysearcher::cuda

#define KEYSEARCHER_GPU_DEVICE_INLINE __device__ __forceinline__
#define KEYSEARCHER_GPU_UNROLL _Pragma("unroll")
#define KEYSEARCHER_GPU_NO_UNROLL _Pragma("unroll 1")
#include "../gpu/bitslice_core.hpp"
#undef KEYSEARCHER_GPU_NO_UNROLL
#undef KEYSEARCHER_GPU_UNROLL
#undef KEYSEARCHER_GPU_DEVICE_INLINE

namespace keysearcher::cuda {

using CudaBitsliceCore = gpu::BitsliceCore<CudaBitslicePrimitive>;

}  // namespace keysearcher::cuda
