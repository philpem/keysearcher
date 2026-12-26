/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Metal-oriented decompositions of three-input Boolean truth tables. The
 * CMD05 kernel instantiates 59 tables frequently enough that compact native
 * &, |, ^ and ~ expressions materially reduce instruction count on Apple
 * GPUs. Other tables retain the complete minterm implementation.
 *
 * This header deliberately contains no Metal types or address spaces. The
 * host truth-table test instantiates the same template with std::uint32_t, so
 * every optimized expression remains exhaustively checked against an
 * independently evaluated truth table as the device implementation evolves.
 */
#pragma once

namespace keysearcher {
namespace metal_backend {

/* Bitwise multiplexer matching Metal's bitselect(a, b, c) = (a & ~c) | (b & c).
 * Using a single helper keeps the exact call expressions exhaustively checked
 * by the host truth-table test while emitting native metal::bitselect on Apple
 * GPUs. */
template <typename Word>
inline Word ternary_bitselect(Word when_zero, Word when_one, Word selector)
{
#if defined(__METAL_VERSION__)
    return metal::bitselect(when_zero, when_one, selector);
#else
    return (when_zero & ~selector) | (when_one & selector);
#endif
}

template <unsigned char TruthTable, typename Word>
inline Word ternary_expression(Word input2, Word input1, Word input0)
{
    /* These compact forms were found by relaxation over all 256 truth tables.
     * TruthTable is a template constant, so the Metal compiler removes every
     * unselected branch from each instantiation. */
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
    if (TruthTable == 0x06U)
        return (~input1 ^ ~input0) & ~input2;
    if (TruthTable == 0x0EU)
        return (input0 | input1) & ~input2;
    if (TruthTable == 0x14U)
        return (~input2 ^ ~input1) & ~input0;
    if (TruthTable == 0x20U)
        return input0 & (~input1 & input2);
    if (TruthTable == 0x28U)
        return (~input2 ^ ~input1) & input0;
    if (TruthTable == 0x36U)
        return ~input1 ^ (~input2 & ~input0);
    if (TruthTable == 0x56U)
        return ~input0 ^ (~input2 & ~input1);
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
    if (TruthTable == 0x1AU)
        return (~input2 | ~input1) & (~input2 ^ ~input0);
    if (TruthTable == 0x24U)
        return (~input2 ^ ~input1) & (~input1 ^ ~input0);
    if (TruthTable == 0x2CU)
        return (~input2 ^ ~input1) & (~input2 | input0);
    if (TruthTable == 0x2EU)
        return ternary_bitselect(input0, static_cast<Word>(~input2), input1);
    if (TruthTable == 0x34U)
        return (~input1 | (~input2 & input0)) ^ ~input2;
    if (TruthTable == 0x3AU)
        return ternary_bitselect(input0, static_cast<Word>(~input1), input2);
    if (TruthTable == 0x3EU)
        return (~input2 ^ ~input1) | (~input2 & input0);
    if (TruthTable == 0x42U)
        return (~input2 ^ ~input0) & (~input1 ^ ~input0);
    if (TruthTable == 0x4EU)
        return ternary_bitselect(input1, static_cast<Word>(~input2), input0);
    if (TruthTable == 0x58U)
        return (~input0 | (~input2 & ~input1)) ^ ~input2;
    if (TruthTable == 0x5EU)
        return (~input2 ^ ~input0) | (~input2 & input1);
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
    if (TruthTable == 0x98U)
        return (input0 | (~input2 & ~input1)) ^ ~input1;
    if (TruthTable == 0xACU)
        return ternary_bitselect(input1, input0, input2);
    if (TruthTable == 0xC2U)
        return (~input2 ^ input1) & (input0 | input1);
    if (TruthTable == 0xCAU)
        return ternary_bitselect(input0, input1, input2);
    if (TruthTable == 0xD8U)
        return ternary_bitselect(input2, input1, input0);
    if (TruthTable == 0xE4U)
        return (~input2 | ~input0) ^ (~input1 | input0);
    if (TruthTable == 0x16U)
        return (~input1 ^ (~input2 & ~input0)) & (~input2 | ~input0);
    if (TruthTable == 0x49U)
        return ~input0 ^ ((~input2 ^ ~input1) & (~input2 | ~input0));
    if (TruthTable == 0x79U)
        return ~input0 ^ ((~input2 ^ ~input1) & (~input2 | input0));
    if (TruthTable == 0x86U)
        return (~input0 | (~input1 & input2)) ^ (~input1 | input2);
    if (TruthTable == 0x92U)
        return (~input1 | (~input2 & ~input0)) ^ (~input2 ^ input0);
    if (TruthTable == 0x9EU)
        return (~input1 | (~input2 & input0)) ^ (~input2 ^ input0);
    if (TruthTable == 0xB2U)
        return ((~input1 ^ ~input0) | ~input2) ^ (~input0 | input1);
    if (TruthTable == 0xD4U)
        return ((~input1 ^ ~input0) | ~input2) ^ (~input1 | input0);
    if (TruthTable == 0xE8U)
        return ~input0 ^ ((~input2 ^ ~input1) | (~input1 ^ input0));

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

}  // namespace metal_backend
}  // namespace keysearcher
