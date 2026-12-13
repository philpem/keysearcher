/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Device-only 32-candidate word-bitsliced CMD05 implementation. One bit in
 * each uint32_t plane represents one candidate. The circular linear-feedback
 * shift register (LFSR) form updates only feedback taps instead of shifting
 * all 64 register planes on every nonlinear-function clock.
 */
#pragma once

/* Thirty-two-candidate word-bitsliced fibre search                    */
/* ------------------------------------------------------------------ */

/* One CUDA thread evaluates 32 fibre candidates at once.  Each uint32_t is
 * one bitplane: bit n belongs to candidate n.  The key planes live in shared
 * memory so the NLF state and the 64 data planes can remain in registers
 * without exceeding the architectural register limit. */
struct BitslicedNlfState {
    uint32_t a[32];
    uint32_t b[32];
    uint32_t q[4];
    uint32_t feedback_a;
    uint32_t feedback_b;
    uint32_t sbox5_feedback;
    uint32_t polynomial_select;
    uint32_t output;
    uint32_t shift[8];
};

template <uint8_t TruthTable>
__device__ __forceinline__ uint32_t bitslice_lop3(uint32_t input2,
                                                  uint32_t input1,
                                                  uint32_t input0)
{
    uint32_t result;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(result)
        : "r"(input2), "r"(input1), "r"(input0), "n"(TruthTable));
    return result;
}

#include "bitslice_sbox_networks.cuh"

__device__ __forceinline__ uint32_t bitslice_select(uint32_t select,
                                                     uint32_t one,
                                                     uint32_t zero)
{
    /* LOP3 0xCA implements input2 ? input1 : input0. */
    return bitslice_lop3<0xCA>(select, one, zero);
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
template <unsigned Head, bool UpdatePolynomial, bool AppendOutput>
__device__ __forceinline__ void bitslice_nlf_clock_circular(
        BitslicedNlfState *state)
{
    static_assert(Head < 32, "circular LFSR head must select one bitplane");

    uint32_t sbox1 = bitslice_sbox1(
        state->b[(Head + 10) & 31],
        bitslice_select(state->a[(Head + 15) & 31],
                        state->b[(Head + 24) & 31],
                        state->b[(Head + 4) & 31]),
        state->b[(Head + 17) & 31], state->a[(Head + 7) & 31],
        bitslice_select(state->b[(Head + 26) & 31],
                        state->a[(Head + 17) & 31],
                        state->a[(Head + 13) & 31]),
        state->a[(Head + 27) & 31]);
    uint32_t sbox2 = bitslice_sbox2(
        state->b[(Head + 30) & 31],
        bitslice_select(state->a[(Head + 9) & 31],
                        state->b[(Head + 7) & 31],
                        state->b[(Head + 15) & 31]),
        state->b[(Head + 20) & 31], state->a[(Head + 1) & 31],
        bitslice_select(state->b[(Head + 11) & 31],
                        state->a[(Head + 18) & 31],
                        state->a[(Head + 22) & 31]),
        state->a[(Head + 30) & 31]);
    uint32_t sbox3 = bitslice_sbox3(
        state->b[(Head + 8) & 31],
        bitslice_select(state->a[(Head + 3) & 31],
                        state->b[(Head + 27) & 31],
                        state->b[(Head + 18) & 31]),
        state->b[(Head + 23) & 31], state->a[(Head + 20) & 31],
        bitslice_select(state->b[(Head + 5) & 31],
                        state->a[(Head + 28) & 31],
                        state->a[(Head + 14) & 31]),
        state->a[(Head + 10) & 31]);
    uint32_t sbox4 = bitslice_sbox4(
        state->b[(Head + 21) & 31],
        bitslice_select(state->a[(Head + 29) & 31],
                        state->b[(Head + 12) & 31],
                        state->b[(Head + 28) & 31]),
        state->b[(Head + 6) & 31], state->a[(Head + 11) & 31],
        bitslice_select(state->b[(Head + 1) & 31],
                        state->a[(Head + 25) & 31],
                        state->a[(Head + 4) & 31]),
        state->a[(Head + 16) & 31]);
    uint32_t sbox5_output;
    uint32_t sbox5_feedback;
    bitslice_sbox5(
        state->feedback_b, state->q[3], state->q[2], state->q[1],
        state->q[0], state->feedback_a, &sbox5_output, &sbox5_feedback);

    uint32_t feedback_a = state->a[Head];
    uint32_t feedback_b = state->b[Head] ^ state->sbox5_feedback;
    uint32_t polynomial_select = state->polynomial_select;

#pragma unroll
    for (unsigned bit = 0; bit < 31; bit++) {
        uint32_t mask = 0u - ((GALOIS_A >> bit) & 1u);
        state->a[(Head + bit + 1) & 31] ^= feedback_a & mask;
    }

#pragma unroll
    for (unsigned bit = 0; bit < 31; bit++) {
        uint32_t normal_mask = 0u - ((GALOIS_B >> bit) & 1u);
        uint32_t difference_mask =
            0u - (((GALOIS_B ^ GALOIS_ALT) >> bit) & 1u);
        uint32_t selected_mask = normal_mask ^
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

    if (AppendOutput) {
#pragma unroll
        for (int bit = 7; bit >= 1; bit--)
            state->shift[bit] = state->shift[bit - 1];
        state->shift[0] = sbox5_output;
    }
}

/*
 * Restore the canonical bit-zero-at-index-zero representation after an
 * eight-clock circular block. Each plane moves once; the former shift-based
 * implementation moved almost every plane on every clock.
 */
__device__ __forceinline__ void bitslice_rotate_left_eight(uint32_t value[32])
{
    uint32_t saved = value[0];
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
__device__ __forceinline__ void bitslice_rotate_left_six(uint32_t value[32])
{
    uint32_t saved = value[0];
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

__device__ __forceinline__ void bitslice_nlf_eight_clocks_circular(
        BitslicedNlfState *state)
{
    bitslice_nlf_clock_circular<0, true, false>(state);
    bitslice_nlf_clock_circular<1, false, false>(state);
    bitslice_nlf_clock_circular<2, true, false>(state);
    bitslice_nlf_clock_circular<3, false, false>(state);
    bitslice_nlf_clock_circular<4, true, false>(state);
    bitslice_nlf_clock_circular<5, false, false>(state);
    bitslice_nlf_clock_circular<6, true, false>(state);
    bitslice_nlf_clock_circular<7, false, false>(state);
    bitslice_rotate_left_eight(state->a);
    bitslice_rotate_left_eight(state->b);
}

__device__ __forceinline__ void bitslice_nlf_final_six_clocks_circular(
        BitslicedNlfState *state)
{
    bitslice_nlf_clock_circular<0, true, false>(state);
    bitslice_nlf_clock_circular<1, false, false>(state);
    bitslice_nlf_clock_circular<2, true, false>(state);
    bitslice_nlf_clock_circular<3, false, false>(state);
    bitslice_nlf_clock_circular<4, true, true>(state);
    bitslice_nlf_clock_circular<5, false, false>(state);
    bitslice_rotate_left_six(state->a);
    bitslice_rotate_left_six(state->b);
}

__device__ __forceinline__ void bitslice_nlf_run(BitslicedNlfState *state,
                                                  int clocks)
{
    int output_bits = clocks / SLOW_BIT;
    for (int bit = 0; bit < output_bits; bit++) {
        /* One output period is 62 clocks. The output is sampled on clock 60,
         * then clock 61 completes the period before canonicalisation. */
#pragma unroll 1
        for (int group = 0; group < 7; group++)
            bitslice_nlf_eight_clocks_circular(state);
        bitslice_nlf_final_six_clocks_circular(state);
    }
}

__device__ __forceinline__ uint32_t bitslice_add_plane(uint32_t left,
                                                        uint32_t right,
                                                        uint32_t *carry)
{
    uint32_t result = bitslice_lop3<0x96>(left, right, *carry);
    *carry = bitslice_lop3<0xE8>(left, right, *carry);
    return result;
}

template <unsigned Rotation>
__device__ __forceinline__ void bitslice_cmd05_round(
        const uint32_t *key, uint32_t data[8][8], int clocks)
{
    static_assert(Rotation < 7, "round rotation must select a staging byte");

    uint32_t staged[8][8];
    uint32_t carry = 0;
#pragma unroll
    for (unsigned byte = 0; byte < 7; byte++) {
        unsigned target = (Rotation + byte + 1) % 7;
#pragma unroll
        for (unsigned bit = 0; bit < 8; bit++) {
            staged[target][bit] = bitslice_add_plane(
                key[byte * 8 + bit], data[6 - byte][bit], &carry);
        }
    }

    constexpr unsigned first_staged_byte = (Rotation + 1) % 7;
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        uint32_t next_carry = staged[first_staged_byte][bit] & carry;
        staged[first_staged_byte][bit] ^= carry;
        carry = next_carry;
    }

#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        staged[7][bit] = staged[0][bit] ^ staged[1][bit] ^
                         staged[2][bit] ^ staged[3][bit] ^
                         staged[4][bit] ^ staged[5][bit] ^
                         staged[6][bit];
    }

    BitslicedNlfState state{};
#pragma unroll
    for (unsigned bit = 0; bit < 32; bit++) {
        state.a[bit] = staged[bit / 8][bit % 8];
        state.b[bit] = staged[4 + bit / 8][bit % 8];
    }
    bitslice_nlf_run(&state, clocks);

    uint32_t oldest[8];
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++)
        oldest[bit] = data[7][bit];
#pragma unroll
    for (int byte = 7; byte >= 1; byte--) {
#pragma unroll
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte][bit] = data[byte - 1][bit];
    }
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++)
        data[0][bit] = state.shift[bit] ^ oldest[bit];
}

__device__ __forceinline__ void bitslice_round_dispatch(
        const uint32_t *key, uint32_t data[8][8], unsigned rotation,
        int clocks)
{
    switch (rotation) {
    case 0: bitslice_cmd05_round<0>(key, data, clocks); break;
    case 1: bitslice_cmd05_round<1>(key, data, clocks); break;
    case 2: bitslice_cmd05_round<2>(key, data, clocks); break;
    case 3: bitslice_cmd05_round<3>(key, data, clocks); break;
    case 4: bitslice_cmd05_round<4>(key, data, clocks); break;
    case 5: bitslice_cmd05_round<5>(key, data, clocks); break;
    case 6: bitslice_cmd05_round<6>(key, data, clocks); break;
    }
}

__device__ __forceinline__ uint32_t bitslice_expected_mask(
        const uint32_t value[8], uint8_t expected_value)
{
    uint32_t matches = 0xFFFFFFFFu;
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        matches &= (expected_value >> bit) & 1u
            ? value[bit] : ~value[bit];
    }
    return matches;
}

__device__ __forceinline__ void bitslice_unpack_fibre_key(
        const FibreWork &item, const uint16_t *pair_choices,
        uint32_t local, uint8_t key[7])
{
    uint32_t ordinal = item.first_candidate + local;
    uint32_t pair_index0 = ordinal % item.pair_count[0];
    ordinal /= item.pair_count[0];
    uint32_t pair_index1 = ordinal % item.pair_count[1];
    ordinal /= item.pair_count[1];
    uint32_t pair_index2 = ordinal;

    unpack_pair(pair_choices[item.pair_offset[0] + pair_index0],
                &key[0], &key[6]);
    unpack_pair(pair_choices[item.pair_offset[1] + pair_index1],
                &key[1], &key[5]);
    unpack_pair(pair_choices[item.pair_offset[2] + pair_index2],
                &key[2], &key[4]);
    key[3] = item.middle_byte;
}

__device__ __forceinline__ uint32_t bitslice_load_fibre_group(
        const FibreWork &item, const uint16_t *pair_choices,
        uint32_t first_local, uint32_t *key_planes, uint32_t data[8][8])
{
#pragma unroll
    for (unsigned plane = 0; plane < 56; plane++)
        key_planes[plane] = 0;

    uint32_t remaining = item.candidate_count - first_local;
    uint32_t candidate_count = remaining < 32 ? remaining : 32;
    for (uint32_t lane = 0; lane < candidate_count; lane++) {
        uint8_t key[7];
        bitslice_unpack_fibre_key(item, pair_choices, first_local + lane, key);
#pragma unroll
        for (unsigned byte = 0; byte < 7; byte++) {
#pragma unroll
            for (unsigned bit = 0; bit < 8; bit++) {
                key_planes[byte * 8 + bit] |=
                    static_cast<uint32_t>((key[byte] >> bit) & 1u) << lane;
            }
        }
    }

    uint32_t valid = candidate_count == 32
        ? 0xFFFFFFFFu : (1u << candidate_count) - 1u;
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        data[0][bit] = (item.first_round_output >> bit) & 1u ? valid : 0;
    }
#pragma unroll
    for (unsigned byte = 0; byte < 7; byte++) {
#pragma unroll
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte + 1][bit] = key_planes[byte * 8 + bit];
    }
    return valid;
}

__device__ __forceinline__ uint32_t bitslice_finish_after_first_round(
        const uint32_t *key, uint32_t data[8][8], uint32_t active,
        bool reject_early)
{
    for (int round = 22; round >= 8; round--) {
        bitslice_round_dispatch(key, data, round_key[round],
                                mode_clocks(round_mode[round]));
    }

    for (int round = 7; round >= 0; round--) {
        bitslice_round_dispatch(key, data, round_key[round],
                                mode_clocks(round_mode[round]));
        active &= bitslice_expected_mask(data[0], expected[round]);
        if (reject_early && active == 0)
            return 0;
    }
    return active;
}
