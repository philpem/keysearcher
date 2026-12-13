/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small device helpers shared by production and regression fibre kernels.
 * The including translation unit must include scalar_core.cuh first.
 */
#pragma once

__device__ __forceinline__ void unpack_pair(
    std::uint16_t pair, std::uint8_t* low, std::uint8_t* high)
{
    *low = static_cast<std::uint8_t>(pair);
    *high = static_cast<std::uint8_t>(pair >> 8U);
}

__device__ __forceinline__ std::uint8_t first_round_output(
    const std::uint8_t key[7], const std::uint8_t* sbox)
{
    std::uint8_t data[8];
    for (int index = 0; index < 7; ++index) {
        data[index] = key[index];
    }
    data[7] = 0;
    return cmd05_round(key, data, 23, sbox);
}
