/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Metal forwarding wrapper over the shared provider-neutral factored ternary
 * decompositions in src/gpu/portable_ternary.hpp. Keeping this wrapper preserves
 * existing Metal kernel and host test symbol names while maintaining a single
 * authoritative truth-table header across Metal, SYCL, and host tests.
 */
#pragma once

#include "gpu/portable_ternary.hpp"

namespace keysearcher {
namespace metal_backend {

template <typename Word>
inline Word ternary_bitselect(Word when_zero, Word when_one, Word selector)
{
    return gpu::portable_ternary_bitselect(when_zero, when_one, selector);
}

template <unsigned char TruthTable, typename Word>
inline Word ternary_expression(Word input2, Word input1, Word input0)
{
    return gpu::portable_ternary<TruthTable>(input2, input1, input0);
}

}  // namespace metal_backend
}  // namespace keysearcher
