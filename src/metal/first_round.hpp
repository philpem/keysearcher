/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Metal forwarding wrapper over the shared device-side scalar CMD05 round-23
 * implementation in src/gpu/first_round_device.hpp. Preserves existing Metal
 * kernel and host test symbol names while keeping one authoritative copy of
 * the scalar round-23 preparation logic.
 */
#pragma once

#include "gpu/first_round_device.hpp"

#if defined(__METAL_VERSION__)
#define KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE thread
#else
#define KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE
#endif

namespace keysearcher {
namespace metal_backend {

inline gpu::FixedUInt8 scalar_first_round_output(
    KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE const gpu::FixedUInt8 key[7])
{
    return gpu::scalar_first_round_output(key);
}

}  // namespace metal_backend
}  // namespace keysearcher

#undef KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE
