/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable three-input Boolean truth-table operation used by the HIP adapter.
 * Tests exercise all 256 tables on the host; the HIP adapter supplies the
 * device annotation without changing the expression.
 */
#pragma once

#include <cstdint>

#ifndef KEYSEARCHER_HIP_TERNARY_INLINE
#define KEYSEARCHER_HIP_TERNARY_INLINE inline
#define KEYSEARCHER_HIP_TERNARY_INLINE_WAS_DEFAULTED
#endif

namespace keysearcher::hip_provider {

template <std::uint8_t TruthTable, typename Word>
KEYSEARCHER_HIP_TERNARY_INLINE Word portable_ternary(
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

}  // namespace keysearcher::hip_provider

#ifdef KEYSEARCHER_HIP_TERNARY_INLINE_WAS_DEFAULTED
#undef KEYSEARCHER_HIP_TERNARY_INLINE_WAS_DEFAULTED
#undef KEYSEARCHER_HIP_TERNARY_INLINE
#endif
