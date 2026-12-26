/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Device-only 32-candidate word-bitsliced CMD05 implementation. One bit in
 * each Word plane represents one candidate. The circular linear-feedback
 * shift register (LFSR) form updates only feedback taps instead of shifting
 * all 64 register planes on every nonlinear-function clock. Provider
 * primitives define the 32-bit Word type, ternary Boolean operation and
 * whether arbitrary ternary truth tables are native instructions; that cost
 * information selects the appropriate S-box network at compile time.
 */
#pragma once

#ifndef KEYSEARCHER_GPU_DEVICE_INLINE
#error "define KEYSEARCHER_GPU_DEVICE_INLINE before including bitslice_core.hpp"
#endif
#ifndef KEYSEARCHER_GPU_UNROLL
#error "define KEYSEARCHER_GPU_UNROLL before including bitslice_core.hpp"
#endif
#ifndef KEYSEARCHER_GPU_NO_UNROLL
#error "define KEYSEARCHER_GPU_NO_UNROLL before including bitslice_core.hpp"
#endif

/* Metal requires an address-space qualifier on every pointer and reference.
 * All explicitly qualified storage in this core belongs to the calling
 * thread; CUDA and ordinary C++ express the same ownership implicitly. */
#if defined(__METAL_VERSION__)
#define KEYSEARCHER_GPU_PRIVATE thread
#else
#define KEYSEARCHER_GPU_PRIVATE
#endif

#include "fibre_work.hpp"

#if !defined(__METAL_VERSION__)
#include <cstdint>
#include <type_traits>
#endif

namespace keysearcher {
namespace gpu {

/* UseCompactRoundState is an opt-in performance experiment. The default path
 * retains the qualified staging and output-shift mechanics; providers may
 * instantiate the compact path independently without changing production. */
template <typename Primitive,
          bool UseCompositeSelectSboxes = Primitive::kTernaryIsNative,
          bool UseCompactRoundState = false>
class BitsliceCore {
public:
    using Word = typename Primitive::Word;
#if !defined(__METAL_VERSION__)
    static_assert(std::is_unsigned_v<Word> && sizeof(Word) == 4,
                  "bitslice primitive must provide a 32-bit unsigned word");
#else
    static_assert(sizeof(Word) == 4,
                  "bitslice primitive must provide a 32-bit word");
#endif

private:
    enum : FixedUInt32 {
        kGaloisA = 0x8806A731U,
        kGaloisB = 0x82608EDBU,
        kGaloisAlternative = 0x87E117C3U,
    };
    enum : int { kClocksPerOutputBit = 62 };

    template <FixedUInt8 TruthTable>
    KEYSEARCHER_GPU_DEVICE_INLINE static Word ternary(
        Word input2, Word input1, Word input0)
    {
        return Primitive::template ternary<TruthTable>(input2, input1, input0);
    }

    KEYSEARCHER_GPU_DEVICE_INLINE static int mode_clocks(FixedUInt8 mode)
    {
        switch (mode) {
        case 0x00: return 496;
        case 0x04: return 12896;
        case 0x1C: return 2026160;
        case 0xE1: return 26784;
        case 0xFB: return 114576;
        default: return 496;
        }
    }

    KEYSEARCHER_GPU_DEVICE_INLINE static void unpack_pair(
        FixedUInt16 pair, KEYSEARCHER_GPU_PRIVATE FixedUInt8* low,
        KEYSEARCHER_GPU_PRIVATE FixedUInt8* high)
    {
        *low = static_cast<FixedUInt8>(pair);
        *high = static_cast<FixedUInt8>(pair >> 8U);
    }

    /* Thirty-two-candidate word-bitsliced fibre search. */

/* One device work item evaluates 32 fibre candidates at once. Each Word is
 * one bitplane: bit n belongs to candidate n. The caller owns the key-plane
 * storage and may supply either a pointer or an indexable device-specific
 * view. This core keeps only the nonlinear-function state and data planes
 * local to the work item. */
struct BitslicedNlfState {
    Word a[32];
    Word b[32];
    Word q[4];
    Word feedback_a;
    Word feedback_b;
    Word sbox5_feedback;
    Word polynomial_select;
    Word output;
    Word shift[8];
};

#include "bitslice_sbox_networks.inc"
#include "bitslice_composite_sbox_networks.inc"

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_select(Word select,
                                                     Word one,
                                                     Word zero)
{
    /* Ternary truth table 0xCA implements input2 ? input1 : input0. */
    return ternary<0xCA>(select, one, zero);
}

/* The composite networks save one ternary operation apiece by absorbing the
 * two selects feeding S-box inputs 1 and 4. They are profitable when ternary
 * evaluation is one native instruction, as it is for NVIDIA LOP3. Portable
 * ternary decompositions retain the smaller six-input networks and explicit
 * selects because the cost of an arbitrary truth table is not uniform. */
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_sbox1_with_selects(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    if (UseCompositeSelectSboxes) {
        return bitslice_composite_sbox1(
            input0, input1_select, input1_one, input1_zero, input2, input3,
            input4_select, input4_one, input4_zero, input5);
    }
    return bitslice_sbox1(
        input0, bitslice_select(input1_select, input1_one, input1_zero),
        input2, input3,
        bitslice_select(input4_select, input4_one, input4_zero), input5);
}

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_sbox2_with_selects(
        Word input0, Word input1_select, Word input1_one, Word input1_zero,
        Word input2, Word input3,
        Word input4_select, Word input4_one, Word input4_zero, Word input5)
{
    if (UseCompositeSelectSboxes) {
        return bitslice_composite_sbox2(
            input0, input1_select, input1_one, input1_zero, input2, input3,
            input4_select, input4_one, input4_zero, input5);
    }
    return bitslice_sbox2(
        input0, bitslice_select(input1_select, input1_one, input1_zero),
        input2, input3,
        bitslice_select(input4_select, input4_one, input4_zero), input5);
}

/*
 * Advance one NLF clock while logical LFSR bit zero is stored at Head.
 *
 * A conventional bitsliced shift copies nearly every one of the 64 LFSR
 * planes on every clock. In circular form the unchanged planes remain in
 * place: only Galois tap destinations and B's new feedback plane are written.
 * Head is a template argument so every tap remains statically addressed and
 * the compiler can keep the complete state in registers.
 */
template <unsigned Head, bool UpdatePolynomial>
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_nlf_clock_circular(
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state)
{
    static_assert(Head < 32, "circular LFSR head must select one bitplane");

    Word sbox1 = bitslice_sbox1_with_selects(
        state->b[(Head + 10) & 31],
        state->a[(Head + 15) & 31],
        state->b[(Head + 24) & 31], state->b[(Head + 4) & 31],
        state->b[(Head + 17) & 31], state->a[(Head + 7) & 31],
        state->b[(Head + 26) & 31],
        state->a[(Head + 17) & 31], state->a[(Head + 13) & 31],
        state->a[(Head + 27) & 31]);
    Word sbox2 = bitslice_sbox2_with_selects(
        state->b[(Head + 30) & 31],
        state->a[(Head + 9) & 31],
        state->b[(Head + 7) & 31], state->b[(Head + 15) & 31],
        state->b[(Head + 20) & 31], state->a[(Head + 1) & 31],
        state->b[(Head + 11) & 31],
        state->a[(Head + 18) & 31], state->a[(Head + 22) & 31],
        state->a[(Head + 30) & 31]);
    Word sbox3 = bitslice_sbox3(
        state->b[(Head + 8) & 31],
        bitslice_select(state->a[(Head + 3) & 31],
                        state->b[(Head + 27) & 31],
                        state->b[(Head + 18) & 31]),
        state->b[(Head + 23) & 31], state->a[(Head + 20) & 31],
        bitslice_select(state->b[(Head + 5) & 31],
                        state->a[(Head + 28) & 31],
                        state->a[(Head + 14) & 31]),
        state->a[(Head + 10) & 31]);
    Word sbox4 = bitslice_sbox4(
        state->b[(Head + 21) & 31],
        bitslice_select(state->a[(Head + 29) & 31],
                        state->b[(Head + 12) & 31],
                        state->b[(Head + 28) & 31]),
        state->b[(Head + 6) & 31], state->a[(Head + 11) & 31],
        bitslice_select(state->b[(Head + 1) & 31],
                        state->a[(Head + 25) & 31],
                        state->a[(Head + 4) & 31]),
        state->a[(Head + 16) & 31]);
    Word sbox5_output;
    Word sbox5_feedback;
    bitslice_sbox5(
        state->feedback_b, state->q[3], state->q[2], state->q[1],
        state->q[0], state->feedback_a, &sbox5_output, &sbox5_feedback);

    Word feedback_a = state->a[Head];
    Word feedback_b = state->b[Head] ^ state->sbox5_feedback;
    Word polynomial_select = state->polynomial_select;

KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 31; bit++) {
        Word mask = 0u - ((kGaloisA >> bit) & 1u);
        state->a[(Head + bit + 1) & 31] ^= feedback_a & mask;
    }

KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 31; bit++) {
        Word normal_mask = 0u - ((kGaloisB >> bit) & 1u);
        Word difference_mask =
            0u - (((kGaloisB ^ kGaloisAlternative) >> bit) & 1u);
        Word selected_mask = normal_mask ^
            (polynomial_select & difference_mask);
        state->b[(Head + bit + 1) & 31] ^= feedback_b & selected_mask;
    }

    /* Advancing Head makes the old head plane the new logical bit 31. A's
     * feedback equals that old plane, so it is already correct in place. B's
     * feedback includes S-box state and must replace the old head plane. */
    state->b[Head] = feedback_b;

    if (UpdatePolynomial)
        state->polynomial_select = state->output;
    state->feedback_a = feedback_a;
    state->feedback_b = feedback_b;
    state->q[0] = sbox1;
    state->q[1] = sbox2;
    state->q[2] = sbox3;
    state->q[3] = sbox4;
    state->sbox5_feedback = sbox5_feedback;
    state->output = sbox5_output;
}

/*
 * Restore the canonical bit-zero-at-index-zero representation after an
 * eight-clock circular block. Each plane moves once; the former shift-based
 * implementation moved almost every plane on every clock.
 */
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_rotate_left_eight(
        KEYSEARCHER_GPU_PRIVATE Word value[32])
{
    Word saved = value[0];
    value[0] = value[8];
    value[8] = value[16];
    value[16] = value[24];
    value[24] = saved;

    saved = value[1];
    value[1] = value[9];
    value[9] = value[17];
    value[17] = value[25];
    value[25] = saved;

    saved = value[2];
    value[2] = value[10];
    value[10] = value[18];
    value[18] = value[26];
    value[26] = saved;

    saved = value[3];
    value[3] = value[11];
    value[11] = value[19];
    value[19] = value[27];
    value[27] = saved;

    saved = value[4];
    value[4] = value[12];
    value[12] = value[20];
    value[20] = value[28];
    value[28] = saved;

    saved = value[5];
    value[5] = value[13];
    value[13] = value[21];
    value[21] = value[29];
    value[29] = saved;

    saved = value[6];
    value[6] = value[14];
    value[14] = value[22];
    value[22] = value[30];
    value[30] = saved;

    saved = value[7];
    value[7] = value[15];
    value[15] = value[23];
    value[23] = value[31];
    value[31] = saved;
}

/* Restore the canonical representation after the final six clocks. */
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_rotate_left_six(
        KEYSEARCHER_GPU_PRIVATE Word value[32])
{
    Word saved = value[0];
    value[0] = value[6];
    value[6] = value[12];
    value[12] = value[18];
    value[18] = value[24];
    value[24] = value[30];
    value[30] = value[4];
    value[4] = value[10];
    value[10] = value[16];
    value[16] = value[22];
    value[22] = value[28];
    value[28] = value[2];
    value[2] = value[8];
    value[8] = value[14];
    value[14] = value[20];
    value[20] = value[26];
    value[26] = saved;

    saved = value[1];
    value[1] = value[7];
    value[7] = value[13];
    value[13] = value[19];
    value[19] = value[25];
    value[25] = value[31];
    value[31] = value[5];
    value[5] = value[11];
    value[11] = value[17];
    value[17] = value[23];
    value[23] = value[29];
    value[29] = value[3];
    value[3] = value[9];
    value[9] = value[15];
    value[15] = value[21];
    value[21] = value[27];
    value[27] = saved;
}

KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_nlf_eight_clocks_circular(
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state)
{
    bitslice_nlf_clock_circular<0, true>(state);
    bitslice_nlf_clock_circular<1, false>(state);
    bitslice_nlf_clock_circular<2, true>(state);
    bitslice_nlf_clock_circular<3, false>(state);
    bitslice_nlf_clock_circular<4, true>(state);
    bitslice_nlf_clock_circular<5, false>(state);
    bitslice_nlf_clock_circular<6, true>(state);
    bitslice_nlf_clock_circular<7, false>(state);
    bitslice_rotate_left_eight(state->a);
    bitslice_rotate_left_eight(state->b);
}

/* Run the six-clock tail of one output period. The output sample is available
 * after the fifth clock. The sixth clock and state rotation are needed only
 * when another output period follows. */
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_nlf_output_period_tail(
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state,
        bool retain_sample, bool has_next_period)
{
    bitslice_nlf_clock_circular<0, true>(state);
    bitslice_nlf_clock_circular<1, false>(state);
    bitslice_nlf_clock_circular<2, true>(state);
    bitslice_nlf_clock_circular<3, false>(state);
    bitslice_nlf_clock_circular<4, true>(state);
    if (retain_sample) {
KEYSEARCHER_GPU_UNROLL
        for (int bit = 7; bit >= 1; bit--)
            state->shift[bit] = state->shift[bit - 1];
        state->shift[0] = state->output;
    }

    if (!has_next_period)
        return;
    bitslice_nlf_clock_circular<5, false>(state);
    bitslice_rotate_left_six(state->a);
    bitslice_rotate_left_six(state->b);
}

/* Compact-round output placement avoids the shift register's read-before-
 * overwrite behaviour. Samples arrive most-significant result bit first, so
 * retained_sample identifies the final destination without temporary state. */
KEYSEARCHER_GPU_DEVICE_INLINE static void
bitslice_nlf_output_period_tail_compact(
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state,
        int retained_sample, bool has_next_period)
{
    bitslice_nlf_clock_circular<0, true>(state);
    bitslice_nlf_clock_circular<1, false>(state);
    bitslice_nlf_clock_circular<2, true>(state);
    bitslice_nlf_clock_circular<3, false>(state);
    bitslice_nlf_clock_circular<4, true>(state);
    if (retained_sample >= 0) {
        /* Static indices keep BitslicedNlfState fully promotable by LLVM SROA;
         * a runtime index into state->shift forces the entire struct (including
         * state->a[32] and state->b[32]) onto the thread-private stack. */
        switch (retained_sample) {
        case 0: state->shift[7] = state->output; break;
        case 1: state->shift[6] = state->output; break;
        case 2: state->shift[5] = state->output; break;
        case 3: state->shift[4] = state->output; break;
        case 4: state->shift[3] = state->output; break;
        case 5: state->shift[2] = state->output; break;
        case 6: state->shift[1] = state->output; break;
        case 7: state->shift[0] = state->output; break;
        default: break;
        }
    }

    if (!has_next_period)
        return;
    bitslice_nlf_clock_circular<5, false>(state);
    bitslice_rotate_left_six(state->a);
    bitslice_rotate_left_six(state->b);
}

KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_nlf_run(
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state, int clocks)
{
    const int output_bits = clocks / kClocksPerOutputBit;
    const int first_retained_output = output_bits - 8;
    for (int bit = 0; bit < output_bits; bit++) {
        /* One output period is 62 clocks. The output is sampled on clock 60,
         * then clock 61 completes the period before canonicalisation. Only
         * the final eight samples form the byte returned by the NLF. */
KEYSEARCHER_GPU_NO_UNROLL
        for (int group = 0; group < 7; group++)
            bitslice_nlf_eight_clocks_circular(state);
        bitslice_nlf_output_period_tail(
            state, bit >= first_retained_output, bit + 1 < output_bits);
    }
}

KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_nlf_run_compact(
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state, int clocks)
{
    const int output_bits = clocks / kClocksPerOutputBit;
    const int first_retained_output = output_bits - 8;
    for (int bit = 0; bit < output_bits; bit++) {
KEYSEARCHER_GPU_NO_UNROLL
        for (int group = 0; group < 7; group++)
            bitslice_nlf_eight_clocks_circular(state);
        bitslice_nlf_output_period_tail_compact(
            state, bit - first_retained_output, bit + 1 < output_bits);
    }
}

KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_add_plane(Word left,
                                                        Word right,
        KEYSEARCHER_GPU_PRIVATE Word *carry)
{
    Word result = ternary<0x96>(left, right, *carry);
    *carry = ternary<0xE8>(left, right, *carry);
    return result;
}

/*
 * Build the nonlinear-function input for one key rotation. Rotation changes
 * only this staging permutation; the expensive nonlinear-function and data
 * shift are identical for every rotation. Keeping the common tail outside
 * this template prevents a runtime rotation dispatch from instantiating the
 * complete nonlinear-function implementation seven times.
 */
template <unsigned Rotation, typename KeyPlanes, typename DataPlanes>
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_stage_round(
        KeyPlanes key, DataPlanes data,
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state)
{
    static_assert(Rotation < 7, "round rotation must select a staging byte");

    Word staged[8][8];
    Word carry = 0;
KEYSEARCHER_GPU_UNROLL
    for (unsigned byte = 0; byte < 7; byte++) {
        unsigned target = (Rotation + byte + 1) % 7;
KEYSEARCHER_GPU_UNROLL
        for (unsigned bit = 0; bit < 8; bit++) {
            staged[target][bit] = bitslice_add_plane(
                key[byte * 8 + bit], data[6 - byte][bit], &carry);
        }
    }

    constexpr unsigned first_staged_byte = (Rotation + 1) % 7;
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++) {
        Word next_carry = staged[first_staged_byte][bit] & carry;
        staged[first_staged_byte][bit] ^= carry;
        carry = next_carry;
    }

KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++) {
        staged[7][bit] = staged[0][bit] ^ staged[1][bit] ^
                         staged[2][bit] ^ staged[3][bit] ^
                         staged[4][bit] ^ staged[5][bit] ^
                         staged[6][bit];
    }

KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 32; bit++) {
        state->a[bit] = staged[bit / 8][bit % 8];
        state->b[bit] = staged[4 + bit / 8][bit % 8];
    }
}

template <unsigned SourceByte, unsigned TargetByte, typename KeyPlanes,
          typename DataPlanes>
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_stage_byte(
        KeyPlanes key, DataPlanes data,
        KEYSEARCHER_GPU_PRIVATE Word *carry,
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state)
{
    static_assert(SourceByte < 7, "source byte must select a key byte");
    static_assert(TargetByte < 7, "target byte must select an NLF byte");

KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++) {
        const Word plane = bitslice_add_plane(
            key[SourceByte * 8 + bit], data[6 - SourceByte][bit], carry);
        if (TargetByte < 4)
            state->a[TargetByte * 8 + bit] = plane;
        else
            state->b[(TargetByte - 4) * 8 + bit] = plane;
    }
}

template <unsigned Rotation, typename KeyPlanes, typename DataPlanes>
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_stage_round_compact(
        KeyPlanes key, DataPlanes data,
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state)
{
    static_assert(Rotation < 7, "round rotation must select a staging byte");

    Word carry = 0;
    bitslice_stage_byte<0, (Rotation + 1) % 7>(key, data, &carry, state);
    bitslice_stage_byte<1, (Rotation + 2) % 7>(key, data, &carry, state);
    bitslice_stage_byte<2, (Rotation + 3) % 7>(key, data, &carry, state);
    bitslice_stage_byte<3, (Rotation + 4) % 7>(key, data, &carry, state);
    bitslice_stage_byte<4, (Rotation + 5) % 7>(key, data, &carry, state);
    bitslice_stage_byte<5, (Rotation + 6) % 7>(key, data, &carry, state);
    bitslice_stage_byte<6, Rotation>(key, data, &carry, state);

    /* End-around carry modifies the first staged byte. Its destination is
     * fixed for each Rotation instantiation, allowing the compiler to retain
     * only the selected state array. */
    constexpr unsigned first_staged_byte = (Rotation + 1) % 7;
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++) {
        Word plane = first_staged_byte < 4
            ? state->a[first_staged_byte * 8 + bit]
            : state->b[(first_staged_byte - 4) * 8 + bit];
        const Word next_carry = plane & carry;
        plane ^= carry;
        carry = next_carry;
        if (first_staged_byte < 4)
            state->a[first_staged_byte * 8 + bit] = plane;
        else
            state->b[(first_staged_byte - 4) * 8 + bit] = plane;
    }

    /* State A contains staged bytes 0..3 and the first three bytes of B
     * contain staged bytes 4..6. Form parity directly into B's final byte
     * instead of retaining a second 64-word staging matrix. */
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++) {
        state->b[24 + bit] =
            state->a[bit] ^ state->a[8 + bit] ^
            state->a[16 + bit] ^ state->a[24 + bit] ^
            state->b[bit] ^ state->b[8 + bit] ^ state->b[16 + bit];
    }
}

template <typename KeyPlanes, typename DataPlanes>
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_execute_compact_round(
        KeyPlanes key, DataPlanes data,
        unsigned rotation, int clocks,
        KEYSEARCHER_GPU_PRIVATE BitslicedNlfState *state)
{
    switch (rotation) {
    case 0: bitslice_stage_round_compact<0>(key, data, state); break;
    case 1: bitslice_stage_round_compact<1>(key, data, state); break;
    case 2: bitslice_stage_round_compact<2>(key, data, state); break;
    case 3: bitslice_stage_round_compact<3>(key, data, state); break;
    case 4: bitslice_stage_round_compact<4>(key, data, state); break;
    case 5: bitslice_stage_round_compact<5>(key, data, state); break;
    case 6: bitslice_stage_round_compact<6>(key, data, state); break;
    }
    bitslice_nlf_run_compact(state, clocks);

    Word oldest[8];
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++)
        oldest[bit] = data[7][bit];
KEYSEARCHER_GPU_UNROLL
    for (unsigned byte = 7; byte >= 1; byte--) {
KEYSEARCHER_GPU_UNROLL
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte][bit] = data[byte - 1][bit];
    }
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++)
        data[0][bit] = state->shift[bit] ^ oldest[bit];
}

template <typename KeyPlanes, typename DataPlanes>
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_round_dispatch(
        KeyPlanes key, DataPlanes data,
        unsigned rotation, int clocks)
{
    if (UseCompactRoundState) {
        BitslicedNlfState state;
        /* Staging overwrites A and B, and direct retained-sample placement
         * overwrites every output plane. Only the recurrence seeds start at
         * zero; avoiding blanket initialisation shortens the round prologue
         * and keeps unrelated state out of the compiler's live set. */
        state.q[0] = 0;
        state.q[1] = 0;
        state.q[2] = 0;
        state.q[3] = 0;
        state.feedback_a = 0;
        state.feedback_b = 0;
        state.sbox5_feedback = 0;
        state.polynomial_select = 0;
        state.output = 0;
        bitslice_execute_compact_round(key, data, rotation, clocks, &state);
        return;
    }

    /* Keep the qualified production body in its original source shape. The
     * compact experiment uses a separate helper so compiler changes caused by
     * helper extraction cannot contaminate its production comparator. */
    BitslicedNlfState state{};
    switch (rotation) {
    case 0: bitslice_stage_round<0>(key, data, &state); break;
    case 1: bitslice_stage_round<1>(key, data, &state); break;
    case 2: bitslice_stage_round<2>(key, data, &state); break;
    case 3: bitslice_stage_round<3>(key, data, &state); break;
    case 4: bitslice_stage_round<4>(key, data, &state); break;
    case 5: bitslice_stage_round<5>(key, data, &state); break;
    case 6: bitslice_stage_round<6>(key, data, &state); break;
    }
    bitslice_nlf_run(&state, clocks);

    Word oldest[8];
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++)
        oldest[bit] = data[7][bit];
KEYSEARCHER_GPU_UNROLL
    for (unsigned byte = 7; byte >= 1; byte--) {
KEYSEARCHER_GPU_UNROLL
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte][bit] = data[byte - 1][bit];
    }
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++)
        data[0][bit] = state.shift[bit] ^ oldest[bit];
}

template <typename DataRow>
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_expected_mask(
        DataRow value,
        FixedUInt8 expected_value)
{
    Word matches = 0xFFFFFFFFu;
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++) {
        matches &= (static_cast<Word>(expected_value) >> bit) & 1u
            ? value[bit] : ~value[bit];
    }
    return matches;
}

public:
/* Reconstruct one candidate from the mixed-radix pair tables in a work
 * record. The caller must keep local within item.candidate_count. */
template <typename PairChoices>
KEYSEARCHER_GPU_DEVICE_INLINE static void bitslice_unpack_fibre_key(
        KEYSEARCHER_GPU_PRIVATE const FibreWork &item,
        PairChoices pair_choices, Word local,
        KEYSEARCHER_GPU_PRIVATE FixedUInt8 key[7])
{
    Word ordinal = item.first_candidate + local;
    Word pair_index0 = ordinal % item.pair_count[0];
    ordinal /= item.pair_count[0];
    Word pair_index1 = ordinal % item.pair_count[1];
    ordinal /= item.pair_count[1];
    Word pair_index2 = ordinal;

    unpack_pair(pair_choices[item.pair_offset[0] + pair_index0],
                &key[0], &key[6]);
    unpack_pair(pair_choices[item.pair_offset[1] + pair_index1],
                &key[1], &key[5]);
    unpack_pair(pair_choices[item.pair_offset[2] + pair_index2],
                &key[2], &key[4]);
    key[3] = item.middle_byte;
}

/* Reconstruct and transpose up to 32 candidates beginning at first_local.
 * Returns a bit mask identifying the valid lanes in the final partial group. */
template <typename PairChoices, typename KeyPlanes, typename DataPlanes>
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_load_fibre_group(
        KEYSEARCHER_GPU_PRIVATE const FibreWork &item,
        PairChoices pair_choices, Word first_local, KeyPlanes key_planes,
        DataPlanes data)
{
KEYSEARCHER_GPU_UNROLL
    for (unsigned plane = 0; plane < 56; plane++)
        key_planes[plane] = 0;

    Word remaining = item.candidate_count - first_local;
    Word candidate_count = remaining < 32 ? remaining : 32;
    for (Word lane = 0; lane < candidate_count; lane++) {
        FixedUInt8 key[7];
        bitslice_unpack_fibre_key(item, pair_choices, first_local + lane, key);
KEYSEARCHER_GPU_UNROLL
        for (unsigned byte = 0; byte < 7; byte++) {
KEYSEARCHER_GPU_UNROLL
            for (unsigned bit = 0; bit < 8; bit++) {
                key_planes[byte * 8 + bit] |=
                    ((static_cast<Word>(key[byte]) >> bit) & 1u) << lane;
            }
        }
    }

    Word valid = candidate_count == 32
        ? 0xFFFFFFFFu : (1u << candidate_count) - 1u;
KEYSEARCHER_GPU_UNROLL
    for (unsigned bit = 0; bit < 8; bit++) {
        data[0][bit] = (item.first_round_output >> bit) & 1u ? valid : 0;
    }
KEYSEARCHER_GPU_UNROLL
    for (unsigned byte = 0; byte < 7; byte++) {
KEYSEARCHER_GPU_UNROLL
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte + 1][bit] = key_planes[byte * 8 + bit];
    }
    return valid;
}

/* Complete rounds 22 through 0 from the fibre's shared round-23 state and
 * return the lanes whose eight output bytes match target. Schedule and target
 * inputs are indexable views rather than fixed-address-space pointers. This
 * lets Metal retain immutable bytes in constant storage while ordinary C++
 * and CUDA callers continue to pass pointers. */
template <typename KeyPlanes, typename DataPlanes, typename RoundRotations,
          typename RoundModes, typename Target>
KEYSEARCHER_GPU_DEVICE_INLINE static Word bitslice_finish_after_first_round(
        KeyPlanes key, DataPlanes data, Word active,
        bool reject_early, RoundRotations round_rotations,
        RoundModes round_modes, Target target)
{
    if (UseCompactRoundState) {
        /* A single non-unrolled round loop keeps only one inlined copy of
         * bitslice_round_dispatch and bitslice_nlf_run_compact in the device
         * binary, roughly halving instruction-cache footprint on register-
         * constrained GPUs. */
KEYSEARCHER_GPU_NO_UNROLL
        for (int round = 22; round >= 0; round--) {
            bitslice_round_dispatch(key, data, round_rotations[round],
                                    mode_clocks(round_modes[round]));
            if (round < 8) {
                active &= bitslice_expected_mask(data[0], target[round]);
                if (reject_early && active == 0)
                    return 0;
            }
        }
        return active;
    }

    for (int round = 22; round >= 8; round--) {
        bitslice_round_dispatch(key, data, round_rotations[round],
                                mode_clocks(round_modes[round]));
    }

    for (int round = 7; round >= 0; round--) {
        bitslice_round_dispatch(key, data, round_rotations[round],
                                mode_clocks(round_modes[round]));
        active &= bitslice_expected_mask(data[0], target[round]);
        if (reject_early && active == 0)
            return 0;
    }
    return active;
}

};

}  // namespace gpu
}  // namespace keysearcher

#undef KEYSEARCHER_GPU_PRIVATE
