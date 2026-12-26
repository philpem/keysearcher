/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable scalar evaluation of CMD05 round 23 (first_round_output) for
 * GPU-side FibreWork preparation. Every candidate in one canonical fibre
 * shares the same mirrored key-byte sums and centre byte, so round 23
 * produces one shared output byte per fibre. Running this on the GPU avoids
 * hundreds of serial host reference calls per batch, particularly on small
 * fibres.
 *
 * Constants and transitions match src/cmd05.cpp and src/nlf.cpp. This header
 * contains no Metal-only types so the host test suite can verify it directly
 * against keysearcher::cmd05::first_round_output() on every CI platform.
 */
#pragma once

#include "gpu/fibre_work.hpp"

#if defined(__METAL_VERSION__)
#define KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE thread
#else
#define KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE
#endif

namespace keysearcher {
namespace metal_backend {
namespace detail {

/* Enum constants carry no storage, satisfying Metal's address-space rule for
 * program-scope values while remaining plain compile-time constants in C++. */
enum : gpu::FixedUInt32 {
    kFirstRoundGaloisA = 0x8806A731U,
    kFirstRoundGaloisB = 0x82608EDBU,
    kFirstRoundGaloisAlternative = 0x87E117C3U,
    kFirstRoundRotation = 2U,
    kFirstRoundOutputBits = 432U,       /* Mode 0xE1: 26,784 / 62 clocks. */
    kFirstRoundClocksPerBit = 62U,
};

enum : gpu::FixedUInt64 {
    kFirstRoundSbox1 = 0xDE21F58480BF0B76ULL,
    kFirstRoundSbox2 = 0x4E8D36B867946279ULL,
    kFirstRoundSbox3 = 0xD089BE5A3DCB5027ULL,
    kFirstRoundSbox4 = 0xC731CE5272B806CFULL,
    kFirstRoundSbox5Output = 0xBF7CC80120916E7FULL,
    kFirstRoundSbox5Feedback = 0x89F16F487662067EULL,
};

struct FirstRoundNlfState {
    gpu::FixedUInt32 register_a;
    gpu::FixedUInt32 register_b;
    gpu::FixedUInt8 registered_substitution;
    gpu::FixedUInt8 feedback_a;
    gpu::FixedUInt8 feedback_b;
    gpu::FixedUInt8 substitution_5_feedback;
    gpu::FixedUInt8 polynomial_select;
    gpu::FixedUInt8 output;
};

inline gpu::FixedUInt8 first_round_bit(gpu::FixedUInt32 value, unsigned position)
{
    return static_cast<gpu::FixedUInt8>((value >> position) & 1U);
}

inline gpu::FixedUInt8 first_round_select(gpu::FixedUInt8 selector,
                                          gpu::FixedUInt8 when_set,
                                          gpu::FixedUInt8 when_clear)
{
    return selector != 0U ? when_set : when_clear;
}

inline gpu::FixedUInt8 first_round_lookup(gpu::FixedUInt64 table,
                                          gpu::FixedUInt8 input_0,
                                          gpu::FixedUInt8 input_1,
                                          gpu::FixedUInt8 input_2,
                                          gpu::FixedUInt8 input_3,
                                          gpu::FixedUInt8 input_4,
                                          gpu::FixedUInt8 input_5)
{
    const unsigned index = static_cast<unsigned>(input_0) |
                           (static_cast<unsigned>(input_1) << 1U) |
                           (static_cast<unsigned>(input_2) << 2U) |
                           (static_cast<unsigned>(input_3) << 3U) |
                           (static_cast<unsigned>(input_4) << 4U) |
                           (static_cast<unsigned>(input_5) << 5U);
    return static_cast<gpu::FixedUInt8>((table >> index) & 1ULL);
}

inline void first_round_clock(
    KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE FirstRoundNlfState& state,
    bool even_clock)
{
    const gpu::FixedUInt32 register_a = state.register_a;
    const gpu::FixedUInt32 register_b = state.register_b;
    const gpu::FixedUInt8 registered = state.registered_substitution;

    const gpu::FixedUInt8 sbox1 = first_round_lookup(
        kFirstRoundSbox1, first_round_bit(register_b, 10U),
        first_round_select(first_round_bit(register_a, 15U),
                           first_round_bit(register_b, 24U),
                           first_round_bit(register_b, 4U)),
        first_round_bit(register_b, 17U), first_round_bit(register_a, 7U),
        first_round_select(first_round_bit(register_b, 26U),
                           first_round_bit(register_a, 17U),
                           first_round_bit(register_a, 13U)),
        first_round_bit(register_a, 27U));
    const gpu::FixedUInt8 sbox2 = first_round_lookup(
        kFirstRoundSbox2, first_round_bit(register_b, 30U),
        first_round_select(first_round_bit(register_a, 9U),
                           first_round_bit(register_b, 7U),
                           first_round_bit(register_b, 15U)),
        first_round_bit(register_b, 20U), first_round_bit(register_a, 1U),
        first_round_select(first_round_bit(register_b, 11U),
                           first_round_bit(register_a, 18U),
                           first_round_bit(register_a, 22U)),
        first_round_bit(register_a, 30U));
    const gpu::FixedUInt8 sbox3 = first_round_lookup(
        kFirstRoundSbox3, first_round_bit(register_b, 8U),
        first_round_select(first_round_bit(register_a, 3U),
                           first_round_bit(register_b, 27U),
                           first_round_bit(register_b, 18U)),
        first_round_bit(register_b, 23U), first_round_bit(register_a, 20U),
        first_round_select(first_round_bit(register_b, 5U),
                           first_round_bit(register_a, 28U),
                           first_round_bit(register_a, 14U)),
        first_round_bit(register_a, 10U));
    const gpu::FixedUInt8 sbox4 = first_round_lookup(
        kFirstRoundSbox4, first_round_bit(register_b, 21U),
        first_round_select(first_round_bit(register_a, 29U),
                           first_round_bit(register_b, 12U),
                           first_round_bit(register_b, 28U)),
        first_round_bit(register_b, 6U), first_round_bit(register_a, 11U),
        first_round_select(first_round_bit(register_b, 1U),
                           first_round_bit(register_a, 25U),
                           first_round_bit(register_a, 4U)),
        first_round_bit(register_a, 16U));

    const unsigned sbox5_index =
        static_cast<unsigned>(state.feedback_b) |
        static_cast<unsigned>(registered) |
        (static_cast<unsigned>(state.feedback_a) << 5U);
    const gpu::FixedUInt8 sbox5_output = static_cast<gpu::FixedUInt8>(
        (kFirstRoundSbox5Output >> sbox5_index) & 1ULL);
    const gpu::FixedUInt8 sbox5_feedback = static_cast<gpu::FixedUInt8>(
        (kFirstRoundSbox5Feedback >> sbox5_index) & 1ULL);

    const gpu::FixedUInt8 feedback_a =
        static_cast<gpu::FixedUInt8>(register_a & 1U);
    const gpu::FixedUInt8 feedback_b = static_cast<gpu::FixedUInt8>(
        (register_b & 1U) ^ state.substitution_5_feedback);

    state.register_a = (register_a >> 1U) ^
                       (feedback_a != 0U ? kFirstRoundGaloisA : 0U);
    const gpu::FixedUInt32 polynomial_b =
        state.polynomial_select != 0U
            ? kFirstRoundGaloisAlternative : kFirstRoundGaloisB;
    state.register_b = (register_b >> 1U) ^
                       (feedback_b != 0U ? polynomial_b : 0U);

    if (even_clock) {
        state.polynomial_select = state.output;
    }
    state.feedback_a = feedback_a;
    state.feedback_b = feedback_b;
    state.registered_substitution = static_cast<gpu::FixedUInt8>(
        (static_cast<unsigned>(sbox1) << 4U) |
        (static_cast<unsigned>(sbox2) << 3U) |
        (static_cast<unsigned>(sbox3) << 2U) |
        (static_cast<unsigned>(sbox4) << 1U));
    state.substitution_5_feedback = sbox5_feedback;
    state.output = sbox5_output;
}

}  // namespace detail

/* Compute the CMD05 round-23 output byte for a seven-byte key. Initial state
 * is key[0..6] || 0x00, so oldest_state is zero and the returned byte equals
 * the raw NLF result for mode 0xE1. */
inline gpu::FixedUInt8 scalar_first_round_output(
    KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE const gpu::FixedUInt8 key[7])
{
    gpu::FixedUInt8 nlf_input[8];
    gpu::FixedUInt16 sum = 0U;
    for (unsigned index = 0U; index < 7U; ++index) {
        sum = static_cast<gpu::FixedUInt16>(
            static_cast<unsigned>(key[index]) +
            static_cast<unsigned>(key[6U - index]) +
            static_cast<unsigned>(sum >> 8U));
        nlf_input[(detail::kFirstRoundRotation + index + 1U) % 7U] =
            static_cast<gpu::FixedUInt8>(sum & 0xFFU);
    }
    const unsigned first_byte = (detail::kFirstRoundRotation + 1U) % 7U;
    nlf_input[first_byte] = static_cast<gpu::FixedUInt8>(
        (static_cast<unsigned>(nlf_input[first_byte]) +
         static_cast<unsigned>(sum >> 8U)) & 0xFFU);
    nlf_input[7] = static_cast<gpu::FixedUInt8>(
        nlf_input[0] ^ nlf_input[1] ^ nlf_input[2] ^ nlf_input[3] ^
        nlf_input[4] ^ nlf_input[5] ^ nlf_input[6]);

    detail::FirstRoundNlfState state{};
    state.register_a =
        static_cast<gpu::FixedUInt32>(nlf_input[0]) |
        (static_cast<gpu::FixedUInt32>(nlf_input[1]) << 8U) |
        (static_cast<gpu::FixedUInt32>(nlf_input[2]) << 16U) |
        (static_cast<gpu::FixedUInt32>(nlf_input[3]) << 24U);
    state.register_b =
        static_cast<gpu::FixedUInt32>(nlf_input[4]) |
        (static_cast<gpu::FixedUInt32>(nlf_input[5]) << 8U) |
        (static_cast<gpu::FixedUInt32>(nlf_input[6]) << 16U) |
        (static_cast<gpu::FixedUInt32>(nlf_input[7]) << 24U);

    gpu::FixedUInt8 output_byte = 0U;
    for (unsigned bit = 0U; bit < detail::kFirstRoundOutputBits; ++bit) {
        for (unsigned step = 0U; step < detail::kFirstRoundClocksPerBit - 1U;
             ++step) {
            detail::first_round_clock(state, (step & 1U) == 0U);
        }
        output_byte = static_cast<gpu::FixedUInt8>(
            (static_cast<unsigned>(output_byte) << 1U) |
            static_cast<unsigned>(state.output));
        /* Clock 61 is odd because kFirstRoundClocksPerBit (62) is even. */
        detail::first_round_clock(state, false);
    }
    return output_byte;
}

}  // namespace metal_backend
}  // namespace keysearcher

#undef KEYSEARCHER_METAL_FIRST_ROUND_PRIVATE
