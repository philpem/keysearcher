/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * x86 word-bitsliced core for the CPU CMD $05 verifier.
 *
 * This source is compiled once for 256-bit AVX2 and once for baseline 128-bit
 * SSE2. One vector is a bitplane containing one state bit per candidate key, so
 * Boolean instructions advance 256 or 128 independent nonlinear-function
 * states at once. The public C interfaces accept ordinary seven-byte keys; this
 * file owns their transposition and inverse output transform, while the C++
 * search layer owns fibre enumeration, runtime ISA selection and scheduling.
 *
 * These ISAs have only two-input Boolean instructions. ternary_word() decomposes
 * each compile-time three-input truth table into binary operations, choosing
 * the cheapest of its three Shannon splits.  The S-box DAGs originate from
 * ../gpu_cmd05_verifier/bitslice_sbox_networks.cuh. S-box 1 deliberately
 * retains the structured 13-node network: the newer 12-node GPU network uses
 * costlier ternary functions and measured about 4% slower after AVX2 binary
 * decomposition. The explicit regression interface verifies complete output
 * bytes against the independently implemented candidate-lane core.
 */

#include "cpu_cmd05_bitslice.h"
#include "cpu_cmd05_constants.h"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

/* Compiler-specific function attributes are isolated here because they form
 * part of this performance-critical implementation rather than its interface.
 * Both spellings preserve the same forced-inline and staging-boundary policy. */
#if defined(_MSC_VER)
#define KEYSEARCHER_ALWAYS_INLINE __forceinline
#define KEYSEARCHER_NOINLINE __declspec(noinline)
#else
#define KEYSEARCHER_ALWAYS_INLINE __attribute__((always_inline)) inline
#define KEYSEARCHER_NOINLINE __attribute__((noinline))
#endif

namespace {

#if defined(KEYSEARCHER_BITSLICE_AVX2)
inline constexpr unsigned kBitsliceCandidates = CMD05_BITSLICE_CANDIDATES;
inline constexpr unsigned kVectorWords = 4U;

struct Bits {
    __m256i value;
};
#elif defined(KEYSEARCHER_BITSLICE_SSE2)
inline constexpr unsigned kBitsliceCandidates =
    CMD05_SSE2_BITSLICE_CANDIDATES;
inline constexpr unsigned kVectorWords = 2U;

struct Bits {
    __m128i value;
};
#else
#error "select exactly one CMD05 bitslice instruction set"
#endif

inline Bits operator&(Bits left, Bits right)
{
#if defined(KEYSEARCHER_BITSLICE_AVX2)
    return {_mm256_and_si256(left.value, right.value)};
#else
    return {_mm_and_si128(left.value, right.value)};
#endif
}

inline Bits operator|(Bits left, Bits right)
{
#if defined(KEYSEARCHER_BITSLICE_AVX2)
    return {_mm256_or_si256(left.value, right.value)};
#else
    return {_mm_or_si128(left.value, right.value)};
#endif
}

inline Bits operator^(Bits left, Bits right)
{
#if defined(KEYSEARCHER_BITSLICE_AVX2)
    return {_mm256_xor_si256(left.value, right.value)};
#else
    return {_mm_xor_si128(left.value, right.value)};
#endif
}

inline Bits operator~(Bits operand)
{
#if defined(KEYSEARCHER_BITSLICE_AVX2)
    return {_mm256_xor_si256(operand.value, _mm256_set1_epi64x(-1))};
#else
    return {_mm_xor_si128(operand.value, _mm_set1_epi64x(-1))};
#endif
}

inline Bits zero_bits()
{
#if defined(KEYSEARCHER_BITSLICE_AVX2)
    return {_mm256_setzero_si256()};
#else
    return {_mm_setzero_si128()};
#endif
}

inline Bits one_bits()
{
    return ~zero_bits();
}

Bits load_words(const std::uint64_t words[kVectorWords])
{
#if defined(KEYSEARCHER_BITSLICE_AVX2)
    return {_mm256_set_epi64x(
        static_cast<std::int64_t>(words[3]),
        static_cast<std::int64_t>(words[2]),
        static_cast<std::int64_t>(words[1]),
        static_cast<std::int64_t>(words[0]))};
#else
    return {_mm_set_epi64x(
        static_cast<std::int64_t>(words[1]),
        static_cast<std::int64_t>(words[0]))};
#endif
}

void store_words(Bits bits, std::uint64_t words[kVectorWords])
{
#if defined(KEYSEARCHER_BITSLICE_AVX2)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(words), bits.value);
#else
    _mm_storeu_si128(reinterpret_cast<__m128i*>(words), bits.value);
#endif
}

/*
 * Express a two-input truth table in algebraic normal form.  Truth-table bit
 * (input1 * 2 + input0) is the result for that assignment.
 */
template <unsigned Truth>
inline Bits truth2(Bits input1, Bits input0)
{
    static_assert(Truth < 16, "two-input truth table exceeds four bits");
    constexpr bool constant = (Truth & 1u) != 0;
    constexpr bool use_input0 = (((Truth >> 1) ^ Truth) & 1u) != 0;
    constexpr bool use_input1 = (((Truth >> 2) ^ Truth) & 1u) != 0;
    constexpr bool use_product =
        (((Truth >> 3) ^ (Truth >> 2) ^ (Truth >> 1) ^ Truth) & 1u) != 0;

    Bits result = zero_bits();
    if constexpr (constant)
        result = one_bits();
    if constexpr (use_input0)
        result = result ^ input0;
    if constexpr (use_input1)
        result = result ^ input1;
    if constexpr (use_product)
        result = result ^ (input1 & input0);
    return result;
}

constexpr unsigned truth2_cost(unsigned truth)
{
    const unsigned constant = truth & 1u;
    const unsigned input0 = ((truth >> 1) ^ truth) & 1u;
    const unsigned input1 = ((truth >> 2) ^ truth) & 1u;
    const unsigned product =
        ((truth >> 3) ^ (truth >> 2) ^ (truth >> 1) ^ truth) & 1u;
    const unsigned terms = constant + input0 + input1 + product;
    return (product ? 1u : 0u) + (terms > 0 ? terms - 1 : 0);
}

constexpr unsigned cofactor_input1(unsigned truth, unsigned value)
{
    unsigned result = 0;
    for (unsigned input2 = 0; input2 < 2; input2++) {
        for (unsigned input0 = 0; input0 < 2; input0++) {
            const unsigned source = (input2 << 2) | (value << 1) | input0;
            const unsigned target = (input2 << 1) | input0;
            result |= ((truth >> source) & 1u) << target;
        }
    }
    return result;
}

constexpr unsigned cofactor_input0(unsigned truth, unsigned value)
{
    unsigned result = 0;
    for (unsigned input2 = 0; input2 < 2; input2++) {
        for (unsigned input1 = 0; input1 < 2; input1++) {
            const unsigned source = (input2 << 2) | (input1 << 1) | value;
            const unsigned target = (input2 << 1) | input1;
            result |= ((truth >> source) & 1u) << target;
        }
    }
    return result;
}

constexpr unsigned split_cost(unsigned low, unsigned high)
{
    return low == high ? truth2_cost(low)
                       : truth2_cost(low) + truth2_cost(high) + 3;
}

/*
 * Evaluate a three-input truth table using ordinary two-input vector Boolean
 * operations. Input numbering matches LOP3: input0 is the truth-table index's
 * low bit.
 */
template <unsigned Truth>
inline Bits ternary_word(Bits input2, Bits input1, Bits input0)
{
    static_assert(Truth < 256, "three-input truth table exceeds one byte");
    constexpr unsigned input2_low = Truth & 0x0Fu;
    constexpr unsigned input2_high = Truth >> 4;
    constexpr unsigned input1_low = cofactor_input1(Truth, 0);
    constexpr unsigned input1_high = cofactor_input1(Truth, 1);
    constexpr unsigned input0_low = cofactor_input0(Truth, 0);
    constexpr unsigned input0_high = cofactor_input0(Truth, 1);
    constexpr unsigned cost2 = split_cost(input2_low, input2_high);
    constexpr unsigned cost1 = split_cost(input1_low, input1_high);
    constexpr unsigned cost0 = split_cost(input0_low, input0_high);

    if constexpr (cost2 <= cost1 && cost2 <= cost0) {
        Bits low = truth2<input2_low>(input1, input0);
        if constexpr (input2_low == input2_high) {
            return low;
        } else {
            Bits high = truth2<input2_high>(input1, input0);
            return low ^ (input2 & (low ^ high));
        }
    } else if constexpr (cost1 <= cost0) {
        Bits low = truth2<input1_low>(input2, input0);
        if constexpr (input1_low == input1_high) {
            return low;
        } else {
            Bits high = truth2<input1_high>(input2, input0);
            return low ^ (input1 & (low ^ high));
        }
    } else {
        Bits low = truth2<input0_low>(input2, input1);
        if constexpr (input0_low == input0_high) {
            return low;
        } else {
            Bits high = truth2<input0_high>(input2, input1);
            return low ^ (input0 & (low ^ high));
        }
    }
}

/* ---------- Reduced S-box Boolean networks ---------- */

inline Bits sbox1(Bits input0, Bits input1, Bits input2,
                  Bits input3, Bits input4, Bits input5)
{
    Bits node0 = ternary_word<0x4E>(input5, input4, input2);
    Bits node1 = ternary_word<0x3A>(input3, node0, node0);
    Bits node2 = ternary_word<0x17>(input5, input4, input2);
    Bits node3 = ternary_word<0xCA>(input3, input5, node2);
    Bits node4 = ternary_word<0xCA>(input1, node3, node1);
    Bits node5 = ternary_word<0x8F>(input5, input4, input2);
    Bits node6 = ternary_word<0x61>(input5, input4, input2);
    Bits node7 = ternary_word<0xCA>(input3, node6, node5);
    Bits node8 = ternary_word<0x2C>(input5, input4, input2);
    Bits node9 = ternary_word<0xE9>(input5, input4, input2);
    Bits node10 = ternary_word<0xCA>(input3, node9, node8);
    Bits node11 = ternary_word<0xCA>(input1, node10, node7);
    return ternary_word<0xCA>(input0, node11, node4);
}

inline Bits sbox2(Bits input0, Bits input1, Bits input2,
                  Bits input3, Bits input4, Bits input5)
{
    Bits node0 = ternary_word<0x49>(input5, input4, input3);
    Bits node1 = ternary_word<0x35>(input5, input4, input3);
    Bits node2 = ternary_word<0xCA>(input2, node1, node0);
    Bits node3 = ternary_word<0xEC>(input5, input4, input3);
    Bits node4 = ternary_word<0x8B>(input5, input4, input3);
    Bits node5 = ternary_word<0xCA>(input2, node4, node3);
    Bits node6 = ternary_word<0xCA>(input1, node5, node2);
    Bits node7 = ternary_word<0x3B>(input5, input4, input3);
    Bits node8 = ternary_word<0xCA>(input2, node7, input3);
    Bits node9 = ternary_word<0xD1>(input5, input4, input3);
    Bits node10 = ternary_word<0x54>(input5, input4, input3);
    Bits node11 = ternary_word<0xCA>(input2, node10, node9);
    Bits node12 = ternary_word<0xCA>(input1, node11, node8);
    return ternary_word<0xCA>(input0, node12, node6);
}

inline Bits sbox3(Bits input0, Bits input1, Bits input2,
                  Bits input3, Bits input4, Bits input5)
{
    Bits node0 = ternary_word<0x4D>(input5, input4, input3);
    Bits node1 = ternary_word<0xBA>(input5, input4, input3);
    Bits node2 = ternary_word<0xCA>(input2, node1, node0);
    Bits node3 = ternary_word<0x29>(input5, input4, input3);
    Bits node4 = ternary_word<0x96>(input5, input4, input3);
    Bits node5 = ternary_word<0xCA>(input2, node4, node3);
    Bits node6 = ternary_word<0xCA>(input1, node5, node2);
    Bits node7 = ternary_word<0x35>(input5, input4, input3);
    Bits node8 = ternary_word<0xCA>(input2, node3, node7);
    Bits node9 = ternary_word<0x7C>(input5, input4, input3);
    Bits node10 = ternary_word<0xE4>(input5, input4, input3);
    Bits node11 = ternary_word<0xCA>(input2, node10, node9);
    Bits node12 = ternary_word<0xCA>(input1, node11, node8);
    return ternary_word<0xCA>(input0, node12, node6);
}

inline Bits sbox4(Bits input0, Bits input1, Bits input2,
                  Bits input3, Bits input4, Bits input5)
{
    Bits node0 = ternary_word<0x8F>(input4, input1, input0);
    Bits node1 = ternary_word<0x12>(input4, input1, input0);
    Bits node2 = ternary_word<0xCA>(input5, node1, node0);
    Bits node3 = ternary_word<0x26>(input4, input1, input0);
    Bits node4 = ternary_word<0x7E>(input4, input1, input0);
    Bits node5 = ternary_word<0xCA>(input5, node4, node3);
    Bits node6 = ternary_word<0xCA>(input3, node5, node2);
    Bits node7 = ternary_word<0xBC>(input4, input1, input0);
    Bits node8 = ternary_word<0x35>(input4, input1, input0);
    Bits node9 = ternary_word<0xCA>(input5, node8, node7);
    Bits node10 = ternary_word<0xC5>(input5, input1, node0);
    Bits node11 = ternary_word<0xCA>(input3, node10, node9);
    return ternary_word<0xCA>(input2, node11, node6);
}

inline void sbox5(Bits input0, Bits input1, Bits input2,
                  Bits input3, Bits input4, Bits input5,
                  Bits *output, Bits *feedback)
{
    Bits node0 = ternary_word<0xAF>(input3, input2, input1);
    Bits node1 = ternary_word<0x81>(input3, input2, input1);
    Bits node2 = ternary_word<0xCA>(input5, node1, node0);
    Bits node3 = ternary_word<0x05>(input3, input2, input1);
    Bits node4 = ternary_word<0x3A>(input5, node1, node3);
    Bits node5 = ternary_word<0xCA>(input4, node4, node2);
    Bits node6 = ternary_word<0x77>(input3, input2, input1);
    Bits node7 = ternary_word<0xA0>(input3, input2, input1);
    Bits node8 = ternary_word<0xCA>(input5, node7, node6);
    Bits node9 = ternary_word<0x48>(input3, input2, input1);
    Bits node10 = ternary_word<0xF6>(input3, input2, input1);
    Bits node11 = ternary_word<0xCA>(input5, node10, node9);
    Bits node12 = ternary_word<0xCA>(input4, node11, node8);
    Bits node13 = ternary_word<0xCA>(input0, node12, node5);
    Bits node14 = ternary_word<0x2E>(input3, input2, input1);
    Bits node15 = ternary_word<0xB8>(input3, input2, input1);
    Bits node16 = ternary_word<0xCA>(input5, node15, node14);
    Bits node17 = ternary_word<0xE8>(input3, input2, input1);
    Bits node18 = ternary_word<0x1D>(input3, input2, input1);
    Bits node19 = ternary_word<0xCA>(input5, node18, node17);
    Bits node20 = ternary_word<0xCA>(input4, node19, node16);
    Bits node21 = ternary_word<0x72>(input3, input2, input1);
    Bits node22 = ternary_word<0xC5>(input5, node21, node17);
    Bits node23 = ternary_word<0xAC>(input3, input2, input1);
    Bits node24 = ternary_word<0xC5>(input5, node23, input1);
    Bits node25 = ternary_word<0xCA>(input4, node24, node22);
    Bits node26 = ternary_word<0xCA>(input0, node25, node20);
    *output = node13;
    *feedback = node26;
}

/* ---------- Bitsliced nonlinear-function state and execution ---------- */

struct NlfState {
    Bits a[32];
    Bits b[32];
    Bits q[4];
    Bits feedback_a;
    Bits feedback_b;
    Bits sbox5_feedback;
    Bits polynomial_select;
    Bits output;
    Bits shift[8];
};

inline Bits select_bits(Bits select, Bits one, Bits zero)
{
    return zero ^ (select & (one ^ zero));
}

/*
 * Advance every nonlinear-function state in the selected vector width by one
 * clock. The two template flags make the alternating polynomial update and
 * byte-output shift compile-time decisions in the 62-clock inner schedule.
 */
template <bool UpdatePolynomial, bool AppendOutput>
KEYSEARCHER_ALWAYS_INLINE void nlf_clock(NlfState *state)
{
    Bits sbox1_output = sbox1(
        state->b[10],
        select_bits(state->a[15], state->b[24], state->b[4]),
        state->b[17],
        state->a[7],
        select_bits(state->b[26], state->a[17], state->a[13]),
        state->a[27]);
    Bits sbox2_output = sbox2(
        state->b[30],
        select_bits(state->a[9], state->b[7], state->b[15]),
        state->b[20],
        state->a[1],
        select_bits(state->b[11], state->a[18], state->a[22]),
        state->a[30]);
    Bits sbox3_output = sbox3(
        state->b[8],
        select_bits(state->a[3], state->b[27], state->b[18]),
        state->b[23],
        state->a[20],
        select_bits(state->b[5], state->a[28], state->a[14]),
        state->a[10]);
    Bits sbox4_output = sbox4(
        state->b[21],
        select_bits(state->a[29], state->b[12], state->b[28]),
        state->b[6],
        state->a[11],
        select_bits(state->b[1], state->a[25], state->a[4]),
        state->a[16]);
    Bits sbox5_output;
    Bits next_sbox5_feedback;
    sbox5(state->feedback_b,
          state->q[3],
          state->q[2],
          state->q[1],
          state->q[0],
          state->feedback_a,
          &sbox5_output,
          &next_sbox5_feedback);

    Bits feedback_a = state->a[0];
    Bits feedback_b = state->b[0] ^ state->sbox5_feedback;
    Bits polynomial_select = state->polynomial_select;

    for (unsigned bit = 0; bit < 31; bit++) {
        if ((CMD05_GALOIS_A >> bit) & 1u)
            state->a[bit] = state->a[bit + 1] ^ feedback_a;
        else
            state->a[bit] = state->a[bit + 1];
    }
    state->a[31] = feedback_a;

    constexpr uint32_t polynomial_difference =
        CMD05_GALOIS_B ^ CMD05_GALOIS_ALT;
    for (unsigned bit = 0; bit < 31; bit++) {
        if ((polynomial_difference >> bit) & 1u) {
            Bits selected = polynomial_select;
            if ((CMD05_GALOIS_B >> bit) & 1u)
                selected = ~selected;
            state->b[bit] =
                state->b[bit + 1] ^ (feedback_b & selected);
        } else if ((CMD05_GALOIS_B >> bit) & 1u) {
            state->b[bit] = state->b[bit + 1] ^ feedback_b;
        } else {
            state->b[bit] = state->b[bit + 1];
        }
    }
    state->b[31] = feedback_b;

    if constexpr (UpdatePolynomial)
        state->polynomial_select = state->output;
    state->feedback_a = feedback_a;
    state->feedback_b = feedback_b;
    state->q[0] = sbox1_output;
    state->q[1] = sbox2_output;
    state->q[2] = sbox3_output;
    state->q[3] = sbox4_output;
    state->sbox5_feedback = next_sbox5_feedback;
    state->output = sbox5_output;

    if constexpr (AppendOutput) {
        for (int bit = 7; bit >= 1; bit--)
            state->shift[bit] = state->shift[bit - 1];
        state->shift[0] = sbox5_output;
    }
}

/* Keep this boundary out of line so round staging need not remain live in
 * registers throughout the long nonlinear-function calculation. */
KEYSEARCHER_NOINLINE void nlf_run(NlfState *state, int clocks)
{
    const int output_bits = clocks / CMD05_SLOW_BIT;
    for (int output_bit = 0; output_bit < output_bits; output_bit++) {
        for (int pair = 0; pair < 30; pair++) {
            nlf_clock<true, false>(state);
            nlf_clock<false, false>(state);
        }
        nlf_clock<true, true>(state);
        nlf_clock<false, false>(state);
    }
}

/* ---------- Cipher staging and round execution ---------- */

inline Bits add_plane(Bits left, Bits right, Bits *carry)
{
    Bits old_carry = *carry;
    Bits result = left ^ right ^ old_carry;
    *carry = (left & right) | (old_carry & (left | right));
    return result;
}

template <unsigned Rotation>
void cipher_round(const Bits key[56], Bits data[64], int clocks)
{
    static_assert(Rotation < 7, "round rotation exceeds seven staging bytes");
    Bits staged[64];
    Bits carry = zero_bits();

    for (unsigned byte = 0; byte < 7; byte++) {
        const unsigned target = (Rotation + byte + 1) % 7;
        for (unsigned bit = 0; bit < 8; bit++) {
            staged[target * 8 + bit] = add_plane(
                key[byte * 8 + bit],
                data[(6 - byte) * 8 + bit],
                &carry);
        }
    }

    constexpr unsigned first_staged_byte = (Rotation + 1) % 7;
    for (unsigned bit = 0; bit < 8; bit++) {
        Bits &value = staged[first_staged_byte * 8 + bit];
        Bits next_carry = value & carry;
        value = value ^ carry;
        carry = next_carry;
    }

    for (unsigned bit = 0; bit < 8; bit++) {
        Bits parity = staged[bit];
        for (unsigned byte = 1; byte < 7; byte++)
            parity = parity ^ staged[byte * 8 + bit];
        staged[56 + bit] = parity;
    }

    NlfState state{};
    for (unsigned bit = 0; bit < 32; bit++) {
        state.a[bit] = staged[bit];
        state.b[bit] = staged[32 + bit];
    }
    nlf_run(&state, clocks);

    Bits oldest[8];
    for (unsigned bit = 0; bit < 8; bit++)
        oldest[bit] = data[56 + bit];
    for (unsigned byte = 7; byte > 0; --byte) {
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte * 8 + bit] = data[(byte - 1) * 8 + bit];
    }
    for (unsigned bit = 0; bit < 8; bit++)
        data[bit] = state.shift[bit] ^ oldest[bit];
}

int clocks_for_mode(uint8_t mode)
{
    switch (mode) {
    case 0x00:
        return 496;
    case 0x04:
        return 12896;
    case 0xE1:
        return 26784;
    default:
        std::abort();
    }
}

void dispatch_round(const Bits key[56], Bits data[64], int round)
{
    const int clocks = clocks_for_mode(cmd05_round_mode[round]);
    switch (cmd05_round_key[round]) {
    case 0: cipher_round<0>(key, data, clocks); break;
    case 1: cipher_round<1>(key, data, clocks); break;
    case 2: cipher_round<2>(key, data, clocks); break;
    case 3: cipher_round<3>(key, data, clocks); break;
    case 4: cipher_round<4>(key, data, clocks); break;
    case 5: cipher_round<5>(key, data, clocks); break;
    case 6: cipher_round<6>(key, data, clocks); break;
    default: std::abort();
    }
}

/* ---------- Candidate transposition and result extraction ---------- */

Bits transpose_key_plane(const uint8_t keys[][CMD05_KEY_BYTES],
                         unsigned candidate_count,
                         unsigned byte,
                         unsigned bit)
{
    std::uint64_t words[kVectorWords] = {};
    for (unsigned candidate = 0; candidate < candidate_count; candidate++) {
        words[candidate / 64U] |=
            std::uint64_t((keys[candidate][byte] >> bit) & 1U)
            << (candidate % 64U);
    }
    return load_words(words);
}

Bits valid_candidate_mask(unsigned candidate_count)
{
    std::uint64_t words[kVectorWords] = {};
    for (unsigned word = 0U; word < kVectorWords; ++word) {
        const unsigned first_candidate = word * 64U;
        if (candidate_count >= first_candidate + 64U) {
            words[word] = UINT64_MAX;
        } else if (candidate_count > first_candidate) {
            words[word] =
                (UINT64_C(1) << (candidate_count - first_candidate)) - 1;
        }
    }
    return load_words(words);
}

void initialise_batch(const uint8_t keys[][CMD05_KEY_BYTES],
                      unsigned candidate_count,
                      uint8_t first_round_output,
                      Bits key_planes[56],
                      Bits data_planes[64])
{
    Bits valid = valid_candidate_mask(candidate_count);
    for (unsigned byte = 0; byte < CMD05_KEY_BYTES; byte++) {
        for (unsigned bit = 0; bit < 8; bit++) {
            Bits plane = transpose_key_plane(
                keys, candidate_count, byte, bit);
            key_planes[byte * 8 + bit] = plane;
            data_planes[(byte + 1) * 8 + bit] = plane;
        }
    }
    for (unsigned bit = 0; bit < 8; bit++) {
        data_planes[bit] = ((static_cast<unsigned>(first_round_output) >> bit) & 1u)
            ? valid : zero_bits();
    }
}

Bits expected_mask(const Bits value[8], uint8_t expected)
{
    Bits matches = one_bits();
    for (unsigned bit = 0; bit < 8; bit++)
        matches = matches & (((static_cast<unsigned>(expected) >> bit) & 1u)
            ? value[bit] : ~value[bit]);
    return matches;
}

bool any_candidates(Bits mask)
{
    std::uint64_t words[kVectorWords];
    store_words(mask, words);
    for (const std::uint64_t word : words) {
        if (word != 0U)
            return true;
    }
    return false;
}

int first_candidate(Bits mask)
{
    std::uint64_t words[kVectorWords];
    store_words(mask, words);
    for (unsigned word = 0U; word < kVectorWords; ++word) {
        if (words[word] != 0) {
            unsigned bit = 0U;
            std::uint64_t remaining = words[word];
            while ((remaining & 1U) == 0U) {
                remaining >>= 1U;
                ++bit;
            }
            return static_cast<int>(word * 64U + bit);
        }
    }
    return CMD05_BITSLICE_NO_MATCH;
}

#undef KEYSEARCHER_ALWAYS_INLINE
#undef KEYSEARCHER_NOINLINE

void finish_all_rounds(const Bits key[56], Bits data[64])
{
    for (int round = 22; round >= 0; round--)
        dispatch_round(key, data, round);
}

Bits finish_verification(const Bits key[56], Bits data[64], Bits valid,
                         const uint8_t target[8])
{
    Bits active = valid;
    for (int round = 22; round >= 8; round--)
        dispatch_round(key, data, round);
    for (int round = 7; round >= 0; round--) {
        dispatch_round(key, data, round);
        active = active & expected_mask(data, target[round]);
        if (!any_candidates(active))
            break;
    }
    return active;
}

void unpack_output(const Bits data[64],
                   unsigned candidate_count,
                   uint8_t output[][8])
{
    std::uint64_t plane_words[kVectorWords];
    for (unsigned candidate = 0; candidate < candidate_count; candidate++) {
        for (unsigned byte = 0; byte < 8; byte++)
            output[candidate][byte] = 0;
    }
    for (unsigned byte = 0; byte < 8; byte++) {
        for (unsigned bit = 0; bit < 8; bit++) {
            store_words(data[byte * 8U + bit], plane_words);
            for (unsigned candidate = 0; candidate < candidate_count;
                 candidate++) {
                output[candidate][byte] |= static_cast<uint8_t>(
                    ((plane_words[candidate / 64] >>
                      (candidate % 64)) & 1u) << bit);
            }
        }
    }
}

bool valid_count(unsigned candidate_count)
{
    return candidate_count > 0 && candidate_count <= kBitsliceCandidates;
}

} // namespace

namespace {

int verify_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES],
    unsigned candidate_count,
    uint8_t first_round_output,
    const uint8_t target[8])
{
    if (!valid_count(candidate_count) || target == nullptr)
        return CMD05_BITSLICE_NO_MATCH;

    Bits key_planes[56];
    Bits data_planes[64];
    initialise_batch(
        keys, candidate_count, first_round_output, key_planes, data_planes);
    Bits matches = finish_verification(
        key_planes, data_planes, valid_candidate_mask(candidate_count), target);
    return first_candidate(matches);
}

int decrypt_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES],
    unsigned candidate_count,
    uint8_t first_round_output,
    uint8_t output[][8])
{
    if (!valid_count(candidate_count))
        return -1;

    Bits key_planes[56];
    Bits data_planes[64];
    initialise_batch(
        keys, candidate_count, first_round_output, key_planes, data_planes);
    finish_all_rounds(key_planes, data_planes);
    unpack_output(data_planes, candidate_count, output);
    return 0;
}

}  // namespace

/* ---------- Public instruction-set-specific C interfaces ---------- */

#if defined(KEYSEARCHER_BITSLICE_AVX2)
extern "C" int cmd05_bitslice_verify_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES], unsigned candidate_count,
    uint8_t first_round_output, const uint8_t target[8])
{
    return verify_after_first_round(
        keys, candidate_count, first_round_output, target);
}

extern "C" int cmd05_bitslice_decrypt_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES], unsigned candidate_count,
    uint8_t first_round_output, uint8_t output[][8])
{
    return decrypt_after_first_round(
        keys, candidate_count, first_round_output, output);
}
#else
extern "C" int cmd05_sse2_bitslice_verify_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES], unsigned candidate_count,
    uint8_t first_round_output, const uint8_t target[8])
{
    return verify_after_first_round(
        keys, candidate_count, first_round_output, target);
}

extern "C" int cmd05_sse2_bitslice_decrypt_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES], unsigned candidate_count,
    uint8_t first_round_output, uint8_t output[][8])
{
    return decrypt_after_first_round(
        keys, candidate_count, first_round_output, output);
}
#endif
