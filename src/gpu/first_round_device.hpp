/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable scalar evaluation of CMD05 round 23 (first_round_output) for
 * GPU-side FibreWork preparation. Every candidate in one canonical fibre
 * shares the same mirrored key-byte sums and centre byte, so round 23
 * produces one shared output byte per fibre. Running this on the GPU avoids
 * hundreds of serial host reference calls per batch on small-fibre intervals.
 *
 * Constants and transitions match src/cmd05.cpp and src/nlf.cpp. This header
 * contains no vendor-specific types so Metal, SYCL, CUDA, HIP, and host tests
 * can share one authoritative device-side round-23 helper.
 */
#pragma once

#include "fibre_work.hpp"

#if !defined(KEYSEARCHER_GPU_FIRST_ROUND_INLINE)
#define KEYSEARCHER_GPU_FIRST_ROUND_INLINE inline
#define KEYSEARCHER_GPU_FIRST_ROUND_INLINE_DEFAULTED
#endif

#if defined(__METAL_VERSION__)
#define KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE thread
#else
#define KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE
#endif

namespace keysearcher {
namespace gpu {
namespace first_round_detail {

/* Enum constants carry no storage, satisfying Metal's address-space rule for
 * program-scope values while remaining plain compile-time constants in C++. */
enum : FixedUInt32 {
    kGaloisA = 0x8806A731U,
    kGaloisB = 0x82608EDBU,
    kGaloisAlternative = 0x87E117C3U,
    kRotation = 2U,
    kOutputBits = 432U,       /* Mode 0xE1: 26,784 / 62 clocks. */
    kClocksPerBit = 62U,
};

enum : FixedUInt64 {
    kSbox1 = 0xDE21F58480BF0B76ULL,
    kSbox2 = 0x4E8D36B867946279ULL,
    kSbox3 = 0xD089BE5A3DCB5027ULL,
    kSbox4 = 0xC731CE5272B806CFULL,
    kSbox5Output = 0xBF7CC80120916E7FULL,
    kSbox5Feedback = 0x89F16F487662067EULL,
};

struct FirstRoundNlfState {
    FixedUInt32 register_a;
    FixedUInt32 register_b;
    FixedUInt8 registered_substitution;
    FixedUInt8 feedback_a;
    FixedUInt8 feedback_b;
    FixedUInt8 substitution_5_feedback;
    FixedUInt8 polynomial_select;
    FixedUInt8 output;
};

KEYSEARCHER_GPU_FIRST_ROUND_INLINE FixedUInt8 bit_at(
    FixedUInt32 value, unsigned position)
{
    return static_cast<FixedUInt8>((value >> position) & 1U);
}

KEYSEARCHER_GPU_FIRST_ROUND_INLINE FixedUInt8 select_bit(
    FixedUInt8 selector, FixedUInt8 when_set, FixedUInt8 when_clear)
{
    return selector != 0U ? when_set : when_clear;
}

KEYSEARCHER_GPU_FIRST_ROUND_INLINE FixedUInt8 lookup_sbox(
    FixedUInt64 table,
    FixedUInt8 input_0, FixedUInt8 input_1, FixedUInt8 input_2,
    FixedUInt8 input_3, FixedUInt8 input_4, FixedUInt8 input_5)
{
    const unsigned index = static_cast<unsigned>(input_0) |
                           (static_cast<unsigned>(input_1) << 1U) |
                           (static_cast<unsigned>(input_2) << 2U) |
                           (static_cast<unsigned>(input_3) << 3U) |
                           (static_cast<unsigned>(input_4) << 4U) |
                           (static_cast<unsigned>(input_5) << 5U);
    return static_cast<FixedUInt8>((table >> index) & 1ULL);
}

KEYSEARCHER_GPU_FIRST_ROUND_INLINE void clock_nlf(
    KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE FirstRoundNlfState& state,
    bool even_clock)
{
    const FixedUInt32 register_a = state.register_a;
    const FixedUInt32 register_b = state.register_b;
    const FixedUInt8 registered = state.registered_substitution;

    const FixedUInt8 sbox1 = lookup_sbox(
        kSbox1, bit_at(register_b, 10U),
        select_bit(bit_at(register_a, 15U),
                   bit_at(register_b, 24U), bit_at(register_b, 4U)),
        bit_at(register_b, 17U), bit_at(register_a, 7U),
        select_bit(bit_at(register_b, 26U),
                   bit_at(register_a, 17U), bit_at(register_a, 13U)),
        bit_at(register_a, 27U));
    const FixedUInt8 sbox2 = lookup_sbox(
        kSbox2, bit_at(register_b, 30U),
        select_bit(bit_at(register_a, 9U),
                   bit_at(register_b, 7U), bit_at(register_b, 15U)),
        bit_at(register_b, 20U), bit_at(register_a, 1U),
        select_bit(bit_at(register_b, 11U),
                   bit_at(register_a, 18U), bit_at(register_a, 22U)),
        bit_at(register_a, 30U));
    const FixedUInt8 sbox3 = lookup_sbox(
        kSbox3, bit_at(register_b, 8U),
        select_bit(bit_at(register_a, 3U),
                   bit_at(register_b, 27U), bit_at(register_b, 18U)),
        bit_at(register_b, 23U), bit_at(register_a, 20U),
        select_bit(bit_at(register_b, 5U),
                   bit_at(register_a, 28U), bit_at(register_a, 14U)),
        bit_at(register_a, 10U));
    const FixedUInt8 sbox4 = lookup_sbox(
        kSbox4, bit_at(register_b, 21U),
        select_bit(bit_at(register_a, 29U),
                   bit_at(register_b, 12U), bit_at(register_b, 28U)),
        bit_at(register_b, 6U), bit_at(register_a, 11U),
        select_bit(bit_at(register_b, 1U),
                   bit_at(register_a, 25U), bit_at(register_a, 4U)),
        bit_at(register_a, 16U));

    const unsigned sbox5_index =
        static_cast<unsigned>(state.feedback_b) |
        static_cast<unsigned>(registered) |
        (static_cast<unsigned>(state.feedback_a) << 5U);
    const FixedUInt8 sbox5_output = static_cast<FixedUInt8>(
        (kSbox5Output >> sbox5_index) & 1ULL);
    const FixedUInt8 sbox5_feedback = static_cast<FixedUInt8>(
        (kSbox5Feedback >> sbox5_index) & 1ULL);

    const FixedUInt8 feedback_a = static_cast<FixedUInt8>(register_a & 1U);
    const FixedUInt8 feedback_b = static_cast<FixedUInt8>(
        (register_b & 1U) ^ state.substitution_5_feedback);

    state.register_a = (register_a >> 1U) ^
                       (feedback_a != 0U ? kGaloisA : 0U);
    const FixedUInt32 polynomial_b =
        state.polynomial_select != 0U ? kGaloisAlternative : kGaloisB;
    state.register_b = (register_b >> 1U) ^
                       (feedback_b != 0U ? polynomial_b : 0U);

    if (even_clock) {
        state.polynomial_select = state.output;
    }
    state.feedback_a = feedback_a;
    state.feedback_b = feedback_b;
    state.registered_substitution = static_cast<FixedUInt8>(
        (static_cast<unsigned>(sbox1) << 4U) |
        (static_cast<unsigned>(sbox2) << 3U) |
        (static_cast<unsigned>(sbox3) << 2U) |
        (static_cast<unsigned>(sbox4) << 1U));
    state.substitution_5_feedback = sbox5_feedback;
    state.output = sbox5_output;
}

}  // namespace first_round_detail

/* Execute one scalar CMD05 round in place on data[0..7] for a seven-byte key,
 * returning the new state byte data[0]. Mode 0x00 runs 8 output bits (496 NLF
 * clocks), mode 0x04 runs 16 output bits (992 clocks), and mode 0xE1 runs 432
 * output bits (26,784 clocks). */
KEYSEARCHER_GPU_FIRST_ROUND_INLINE FixedUInt8 scalar_cmd05_round(
    KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE const FixedUInt8 key[7],
    KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE FixedUInt8 data[8],
    unsigned rotation, FixedUInt8 mode)
{
    FixedUInt8 nlf_input[8];
    FixedUInt16 sum = 0U;
    for (unsigned index = 0U; index < 7U; ++index) {
        sum = static_cast<FixedUInt16>(
            static_cast<unsigned>(key[index]) +
            static_cast<unsigned>(data[6U - index]) +
            static_cast<unsigned>(sum >> 8U));
        nlf_input[(rotation + index + 1U) % 7U] =
            static_cast<FixedUInt8>(sum & 0xFFU);
    }
    const unsigned first_byte = (rotation + 1U) % 7U;
    nlf_input[first_byte] = static_cast<FixedUInt8>(
        (static_cast<unsigned>(nlf_input[first_byte]) +
         static_cast<unsigned>(sum >> 8U)) & 0xFFU);
    nlf_input[7] = static_cast<FixedUInt8>(
        nlf_input[0] ^ nlf_input[1] ^ nlf_input[2] ^ nlf_input[3] ^
        nlf_input[4] ^ nlf_input[5] ^ nlf_input[6]);

    first_round_detail::FirstRoundNlfState state{};
    state.register_a =
        static_cast<FixedUInt32>(nlf_input[0]) |
        (static_cast<FixedUInt32>(nlf_input[1]) << 8U) |
        (static_cast<FixedUInt32>(nlf_input[2]) << 16U) |
        (static_cast<FixedUInt32>(nlf_input[3]) << 24U);
    state.register_b =
        static_cast<FixedUInt32>(nlf_input[4]) |
        (static_cast<FixedUInt32>(nlf_input[5]) << 8U) |
        (static_cast<FixedUInt32>(nlf_input[6]) << 16U) |
        (static_cast<FixedUInt32>(nlf_input[7]) << 24U);

    unsigned output_bits = 8U;
    if (mode == 0xE1U) {
        output_bits = first_round_detail::kOutputBits;
    } else if (mode == 0x04U) {
        output_bits = 208U;       /* Mode 0x04: 12,896 / 62 clocks. */
    }

    FixedUInt8 output_byte = 0U;
    for (unsigned bit = 0U; bit < output_bits; ++bit) {
        for (unsigned step = 0U; step < first_round_detail::kClocksPerBit - 1U;
             ++step) {
            first_round_detail::clock_nlf(state, (step & 1U) == 0U);
        }
        output_byte = static_cast<FixedUInt8>(
            (static_cast<unsigned>(output_byte) << 1U) |
            static_cast<unsigned>(state.output));
        /* Clock 61 is odd because kClocksPerBit (62) is even. */
        first_round_detail::clock_nlf(state, false);
    }

    const FixedUInt8 oldest = data[7];
    for (unsigned byte = 7U; byte >= 1U; --byte) {
        data[byte] = data[byte - 1U];
    }
    data[0] = static_cast<FixedUInt8>(output_byte ^ oldest);
    return data[0];
}

/* Compute the CMD05 round-23 output byte for a seven-byte key. Initial state
 * is key[0..6] || 0x00, so oldest_state is zero and the returned byte equals
 * the raw NLF result for mode 0xE1. */
KEYSEARCHER_GPU_FIRST_ROUND_INLINE FixedUInt8 scalar_first_round_output(
    KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE const FixedUInt8 key[7])
{
    FixedUInt8 state[8];
    for (unsigned index = 0U; index < 7U; ++index) {
        state[index] = key[index];
    }
    state[7] = 0U;
    return scalar_cmd05_round(
        key, state, first_round_detail::kRotation, 0xE1U);
}

/* Verify rounds 6 through 0 for a candidate that already matched byte 7 of
 * target after round 7, stopping immediately on the first mismatching byte. */
template <typename RoundRotations, typename RoundModes, typename Target>
KEYSEARCHER_GPU_FIRST_ROUND_INLINE bool scalar_verify_rounds6_to_0(
    KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE const FixedUInt8 key[7],
    KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE FixedUInt8 data[8],
    RoundRotations round_rotations, RoundModes round_modes, Target target)
{
    for (int round = 6; round >= 0; --round) {
        if (scalar_cmd05_round(key, data, round_rotations[round],
                               round_modes[round]) != target[round]) {
            return false;
        }
    }
    return true;
}

}  // namespace gpu
}  // namespace keysearcher

#undef KEYSEARCHER_GPU_FIRST_ROUND_PRIVATE
#if defined(KEYSEARCHER_GPU_FIRST_ROUND_INLINE_DEFAULTED)
#undef KEYSEARCHER_GPU_FIRST_ROUND_INLINE
#undef KEYSEARCHER_GPU_FIRST_ROUND_INLINE_DEFAULTED
#endif
