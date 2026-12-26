/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable factored decompositions of three-input Boolean truth tables shared
 * across GPU providers (Metal, SYCL, and host tests).
 *
 * Every truth table instantiated by both bitslice_sbox_networks.inc (51 tables)
 * and bitslice_composite_sbox_networks.inc (41 tables, 74 unique tables total
 * plus common helpers) has an explicit minimum-operation expression over
 * bitwise &, |, ^, ~ and ternary_bitselect(). Remaining truth tables fall back
 * to the complete minterm expansion.
 *
 * Truth-table bit indexing matches BitsliceCore: bit (4*input2 + 2*input1 +
 * input0) selects the output for that three-bit input assignment.
 *
 * This header intentionally avoids vendor types and standard-library headers so
 * Metal shaders, SYCL device code, and host C++17 exhaustive tests compile the
 * exact same expressions.
 */
#pragma once

#if !defined(KEYSEARCHER_GPU_TERNARY_INLINE)
#define KEYSEARCHER_GPU_TERNARY_INLINE inline
#define KEYSEARCHER_GPU_TERNARY_INLINE_DEFAULTED
#endif

namespace keysearcher {
namespace gpu {

/* Canonical bitwise multiplexer: (when_zero & ~selector) | (when_one & selector).
 * Depth-2 parallel form with no vendor-only intrinsics, so host tests check the
 * exact expression compiled for GPU targets. */
template <typename Word>
KEYSEARCHER_GPU_TERNARY_INLINE Word portable_ternary_bitselect(
    Word when_zero, Word when_one, Word selector)
{
#if defined(KEYSEARCHER_GPU_BITSELECT)
    return KEYSEARCHER_GPU_BITSELECT(when_zero, when_one, selector);
#else
    return (when_zero & ~selector) | (when_one & selector);
#endif
}

template <unsigned char TruthTable, typename Word>
KEYSEARCHER_GPU_TERNARY_INLINE Word portable_ternary(
    Word input2, Word input1, Word input0)
{
    /* Compact factored forms covering every truth table used in both
     * bitslice_sbox_networks.inc and bitslice_composite_sbox_networks.inc.
     * TruthTable is a compile-time template constant, so the compiler folds
     * every unselected branch out of each instantiation. */

    /* 1-operation tables */
    if (TruthTable == 0x44U)
        return ~input0 & input1;
    if (TruthTable == 0x50U)
        return ~input0 & input2;
    if (TruthTable == 0x66U)
        return ~input1 ^ ~input0;
    if (TruthTable == 0x88U)
        return input0 & input1;
    if (TruthTable == 0xEEU)
        return input0 | input1;
    if (TruthTable == 0xFCU)
        return input1 | input2;

    /* 2-operation tables (each folds to a single bfn on Intel Xe/Xe2) */
    if (TruthTable == 0x01U)
        return ~input0 & (~input1 & ~input2);
    if (TruthTable == 0x06U)
        return (~input1 ^ ~input0) & ~input2;
    if (TruthTable == 0x0EU)
        return (input0 | input1) & ~input2;
    if (TruthTable == 0x14U)
        return (~input2 ^ ~input1) & ~input0;
    if (TruthTable == 0x1EU)
        return input2 ^ (input0 | input1);
    if (TruthTable == 0x20U)
        return input0 & (~input1 & input2);
    if (TruthTable == 0x28U)
        return (~input2 ^ ~input1) & input0;
    if (TruthTable == 0x36U)
        return ~input1 ^ (~input2 & ~input0);
    if (TruthTable == 0x4FU)
        return ~input2 | (input1 & ~input0);
    if (TruthTable == 0x56U)
        return ~input0 ^ (~input2 & ~input1);
    if (TruthTable == 0x60U)
        return input2 & (input0 ^ input1);
    if (TruthTable == 0x69U)
        return input0 ^ (input1 ^ ~input2);
    if (TruthTable == 0x6AU)
        return (~input2 | ~input1) ^ ~input0;
    if (TruthTable == 0x6CU)
        return ~input1 ^ (~input2 | ~input0);
    if (TruthTable == 0x70U)
        return (~input1 | ~input0) & input2;
    if (TruthTable == 0x78U)
        return (~input1 | ~input0) ^ ~input2;
    if (TruthTable == 0x87U)
        return (~input1 | ~input0) ^ input2;
    if (TruthTable == 0x96U)
        return ~input1 ^ (~input2 ^ input0);
    if (TruthTable == 0xA6U)
        return ~input0 ^ (~input1 | input2);
    if (TruthTable == 0xA8U)
        return (input1 | input2) & input0;
    if (TruthTable == 0xB0U)
        return input2 & (input0 | ~input1);
    if (TruthTable == 0xB7U)
        return ~input1 | (input0 ^ ~input2);
    if (TruthTable == 0xBEU)
        return (~input2 ^ ~input1) | input0;
    if (TruthTable == 0xC4U)
        return input1 & (~input0 | input2);
    if (TruthTable == 0xC6U)
        return input1 ^ (~input2 & input0);
    if (TruthTable == 0xD0U)
        return (~input0 | input1) & input2;
    if (TruthTable == 0xD2U)
        return (~input0 | input1) ^ ~input2;
    if (TruthTable == 0xE1U)
        return (input0 | input1) ^ ~input2;

    /* Single-multiplexer (bitselect) tables */
    if (TruthTable == 0x2EU)
        return portable_ternary_bitselect(
            input0, static_cast<Word>(~input2), input1);
    if (TruthTable == 0x3AU)
        return portable_ternary_bitselect(
            input0, static_cast<Word>(~input1), input2);
    if (TruthTable == 0x4EU)
        return portable_ternary_bitselect(
            input1, static_cast<Word>(~input2), input0);
    if (TruthTable == 0xACU)
        return portable_ternary_bitselect(input1, input0, input2);
    if (TruthTable == 0xB8U)
        return portable_ternary_bitselect(input2, input0, input1);
    if (TruthTable == 0xCAU)
        return portable_ternary_bitselect(input0, input1, input2);
    if (TruthTable == 0xD8U)
        return portable_ternary_bitselect(input2, input1, input0);
    if (TruthTable == 0xE2U)
        return portable_ternary_bitselect(input0, input2, input1);

    /* 3-operation tables */
    if (TruthTable == 0x1AU)
        return (~input2 | ~input1) & (~input2 ^ ~input0);
    if (TruthTable == 0x24U)
        return (~input2 ^ ~input1) & (~input1 ^ ~input0);
    if (TruthTable == 0x2CU)
        return (~input2 ^ ~input1) & (~input2 | input0);
    if (TruthTable == 0x34U)
        return (~input1 | (~input2 & input0)) ^ ~input2;
    if (TruthTable == 0x3EU)
        return (~input2 ^ ~input1) | (~input2 & input0);
    if (TruthTable == 0x42U)
        return (~input2 ^ ~input0) & (~input1 ^ ~input0);
    if (TruthTable == 0x46U)
        return input0 ^ (input1 | (input0 & input2));
    if (TruthTable == 0x52U)
        return input0 ^ (input2 | (input0 & input1));
    if (TruthTable == 0x58U)
        return (~input0 | (~input2 & ~input1)) ^ ~input2;
    if (TruthTable == 0x5EU)
        return (~input2 ^ ~input0) | (~input2 & input1);
    if (TruthTable == 0x62U)
        return input0 ^ (input1 & (input0 | input2));
    if (TruthTable == 0x64U)
        return (~input0 | (~input2 & ~input1)) ^ ~input1;
    if (TruthTable == 0x6EU)
        return (~input1 | (~input2 & input0)) ^ ~input0;
    if (TruthTable == 0x72U)
        return (~input1 | ~input0) ^ (~input2 & ~input0);
    if (TruthTable == 0x76U)
        return ~input0 ^ (~input1 & (~input2 | input0));
    if (TruthTable == 0x7AU)
        return (~input2 ^ ~input0) | (~input1 & input0);
    if (TruthTable == 0x7CU)
        return input1 ^ ((~input1 | input0) & input2);
    if (TruthTable == 0x91U)
        return input0 ^ (~input1 | (input0 & ~input2));
    if (TruthTable == 0x98U)
        return (input0 | (~input2 & ~input1)) ^ ~input1;
    if (TruthTable == 0xA1U)
        return input0 ^ (~input2 & (input0 | ~input1));
    if (TruthTable == 0xB5U)
        return ~input0 ^ (input2 & (input0 | input1));
    if (TruthTable == 0xBDU)
        return (input0 ^ ~input1) | (input1 ^ input2);
    if (TruthTable == 0xC2U)
        return (~input2 ^ input1) & (input0 | input1);
    if (TruthTable == 0xD3U)
        return ~input1 ^ (input2 & (input0 | input1));
    if (TruthTable == 0xDAU)
        return (input0 & input1) | (input0 ^ input2);
    if (TruthTable == 0xE3U)
        return ~input2 ^ (input1 | (input0 & input2));
    if (TruthTable == 0xE4U)
        return (~input2 | ~input0) ^ (~input1 | input0);

    /* 4-operation tables */
    if (TruthTable == 0x16U)
        return (~input1 ^ (~input2 & ~input0)) & (~input2 | ~input0);
    if (TruthTable == 0x49U)
        return ~input0 ^ ((~input2 ^ ~input1) & (~input2 | ~input0));
    if (TruthTable == 0x4DU)
        return input0 ^ ((input0 ^ input1) | (input0 ^ ~input2));
    if (TruthTable == 0x79U)
        return ~input0 ^ ((~input2 ^ ~input1) & (~input2 | input0));
    if (TruthTable == 0x86U)
        return (~input0 | (~input1 & input2)) ^ (~input1 | input2);
    if (TruthTable == 0x92U)
        return (~input1 | (~input2 & ~input0)) ^ (~input2 ^ input0);
    if (TruthTable == 0x97U)
        return input0 ^ (input1 ^ (input2 | (~input0 & ~input1)));
    if (TruthTable == 0x9EU)
        return (~input1 | (~input2 & input0)) ^ (~input2 ^ input0);
    if (TruthTable == 0xB2U)
        return ((~input1 ^ ~input0) | ~input2) ^ (~input0 | input1);
    if (TruthTable == 0xD4U)
        return ((~input1 ^ ~input0) | ~input2) ^ (~input1 | input0);
    if (TruthTable == 0xD6U)
        return input1 ^ (input2 ^ (input0 | (input1 & input2)));
    if (TruthTable == 0xE8U)
        return ~input0 ^ ((~input2 ^ ~input1) | (~input1 ^ input0));
    if (TruthTable == 0xE9U)
        return input0 ^ (input1 ^ (~input2 | (input0 & input1)));

    /* General minterm fallback for any unspecialised truth table. */
    Word result = 0U;
    if ((TruthTable & 0x01U) != 0U)
        result |= ~input2 & ~input1 & ~input0;
    if ((TruthTable & 0x02U) != 0U)
        result |= ~input2 & ~input1 & input0;
    if ((TruthTable & 0x04U) != 0U)
        result |= ~input2 & input1 & ~input0;
    if ((TruthTable & 0x08U) != 0U)
        result |= ~input2 & input1 & input0;
    if ((TruthTable & 0x10U) != 0U)
        result |= input2 & ~input1 & ~input0;
    if ((TruthTable & 0x20U) != 0U)
        result |= input2 & ~input1 & input0;
    if ((TruthTable & 0x40U) != 0U)
        result |= input2 & input1 & ~input0;
    if ((TruthTable & 0x80U) != 0U)
        result |= input2 & input1 & input0;
    return result;
}

}  // namespace gpu
}  // namespace keysearcher

#if defined(KEYSEARCHER_GPU_TERNARY_INLINE_DEFAULTED)
#undef KEYSEARCHER_GPU_TERNARY_INLINE
#undef KEYSEARCHER_GPU_TERNARY_INLINE_DEFAULTED
#endif
