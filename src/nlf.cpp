/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable recovered ACM/SEC nonlinear function used by CMD05 verification.
 * This is intentionally straightforward reference code. Optimized search paths
 * must be checked against it rather than sharing its implementation.
 */
#include "nlf.hpp"

#include <cstddef>
#include <stdexcept>

namespace keysearcher::cmd05::detail {
namespace {

constexpr std::uint32_t kGaloisA = 0x8806A731U;
constexpr std::uint32_t kGaloisB = 0x82608EDBU;
constexpr std::uint32_t kGaloisAlternative = 0x87E117C3U;
constexpr unsigned kClocksPerOutputBit = 62;

constexpr std::array<std::uint64_t, 6> kSubstitutionBoxes = {
    0xDE21F58480BF0B76ULL,
    0x4E8D36B867946279ULL,
    0xD089BE5A3DCB5027ULL,
    0xC731CE5272B806CFULL,
    0xBF7CC80120916E7FULL,
    0x89F16F487662067EULL,
};

struct State {
    std::uint32_t register_a = 0;
    std::uint32_t register_b = 0;
    std::uint8_t registered_substitution = 0;
    std::uint8_t feedback_a = 0;
    std::uint8_t feedback_b = 0;
    std::uint8_t substitution_5_feedback = 0;
    std::uint8_t polynomial_select = 0;
    std::uint8_t output = 0;
};

std::uint8_t bit(std::uint32_t value, unsigned position)
{
    return static_cast<std::uint8_t>((value >> position) & 1U);
}

std::uint8_t select(std::uint8_t selector, std::uint8_t when_set,
                    std::uint8_t when_clear)
{
    return selector != 0 ? when_set : when_clear;
}

std::uint8_t lookup(std::uint64_t table, std::uint8_t input_0,
                    std::uint8_t input_1, std::uint8_t input_2,
                    std::uint8_t input_3, std::uint8_t input_4,
                    std::uint8_t input_5)
{
    const unsigned index = static_cast<unsigned>(input_0) |
                           (static_cast<unsigned>(input_1) << 1U) |
                           (static_cast<unsigned>(input_2) << 2U) |
                           (static_cast<unsigned>(input_3) << 3U) |
                           (static_cast<unsigned>(input_4) << 4U) |
                           (static_cast<unsigned>(input_5) << 5U);
    return static_cast<std::uint8_t>((table >> index) & 1U);
}

State load_state(const std::array<std::uint8_t, 8>& input)
{
    State state;
    state.register_a = static_cast<std::uint32_t>(input[0]) |
                       (static_cast<std::uint32_t>(input[1]) << 8U) |
                       (static_cast<std::uint32_t>(input[2]) << 16U) |
                       (static_cast<std::uint32_t>(input[3]) << 24U);
    state.register_b = static_cast<std::uint32_t>(input[4]) |
                       (static_cast<std::uint32_t>(input[5]) << 8U) |
                       (static_cast<std::uint32_t>(input[6]) << 16U) |
                       (static_cast<std::uint32_t>(input[7]) << 24U);
    return state;
}

void clock(State& state, bool even_clock)
{
    const std::uint32_t register_a = state.register_a;
    const std::uint32_t register_b = state.register_b;
    const std::uint8_t registered = state.registered_substitution;

    const std::uint8_t substitution_1 = lookup(
        kSubstitutionBoxes[0], bit(register_b, 10),
        select(bit(register_a, 15), bit(register_b, 24), bit(register_b, 4)),
        bit(register_b, 17), bit(register_a, 7),
        select(bit(register_b, 26), bit(register_a, 17), bit(register_a, 13)),
        bit(register_a, 27));
    const std::uint8_t substitution_2 = lookup(
        kSubstitutionBoxes[1], bit(register_b, 30),
        select(bit(register_a, 9), bit(register_b, 7), bit(register_b, 15)),
        bit(register_b, 20), bit(register_a, 1),
        select(bit(register_b, 11), bit(register_a, 18), bit(register_a, 22)),
        bit(register_a, 30));
    const std::uint8_t substitution_3 = lookup(
        kSubstitutionBoxes[2], bit(register_b, 8),
        select(bit(register_a, 3), bit(register_b, 27), bit(register_b, 18)),
        bit(register_b, 23), bit(register_a, 20),
        select(bit(register_b, 5), bit(register_a, 28), bit(register_a, 14)),
        bit(register_a, 10));
    const std::uint8_t substitution_4 = lookup(
        kSubstitutionBoxes[3], bit(register_b, 21),
        select(bit(register_a, 29), bit(register_b, 12), bit(register_b, 28)),
        bit(register_b, 6), bit(register_a, 11),
        select(bit(register_b, 1), bit(register_a, 25), bit(register_a, 4)),
        bit(register_a, 16));

    const unsigned substitution_5_index =
        static_cast<unsigned>(state.feedback_b) |
        static_cast<unsigned>(registered) |
        (static_cast<unsigned>(state.feedback_a) << 5U);
    const std::uint8_t substitution_5_output = static_cast<std::uint8_t>(
        (kSubstitutionBoxes[4] >> substitution_5_index) & 1U);
    const std::uint8_t substitution_5_feedback = static_cast<std::uint8_t>(
        (kSubstitutionBoxes[5] >> substitution_5_index) & 1U);

    const std::uint8_t feedback_a = static_cast<std::uint8_t>(register_a & 1U);
    const std::uint8_t feedback_b = static_cast<std::uint8_t>(
        (register_b & 1U) ^ state.substitution_5_feedback);

    state.register_a = (register_a >> 1U) ^
                       (feedback_a != 0 ? kGaloisA : 0U);
    const std::uint32_t register_b_polynomial =
        state.polynomial_select != 0 ? kGaloisAlternative : kGaloisB;
    state.register_b = (register_b >> 1U) ^
                       (feedback_b != 0 ? register_b_polynomial : 0U);

    if (even_clock) {
        state.polynomial_select = state.output;
    }
    state.feedback_a = feedback_a;
    state.feedback_b = feedback_b;
    state.registered_substitution = static_cast<std::uint8_t>(
        (substitution_1 << 4U) | (substitution_2 << 3U) |
        (substitution_3 << 2U) | (substitution_4 << 1U));
    state.substitution_5_feedback = substitution_5_feedback;
    state.output = substitution_5_output;
}

unsigned mode_clock_count(std::uint8_t mode)
{
    switch (mode) {
    case 0x00:
        return 496;
    case 0x04:
        return 12896;
    case 0x1C:
        return 2026160;
    case 0xE1:
        return 26784;
    case 0xFB:
        return 114576;
    default:
        throw std::invalid_argument("unsupported CMD05 NLF mode");
    }
}

}  // namespace

std::uint8_t run_nlf(const std::array<std::uint8_t, 8>& input,
                     std::uint8_t mode)
{
    State state = load_state(input);
    const unsigned total_clocks = mode_clock_count(mode);
    const unsigned output_bits = total_clocks / kClocksPerOutputBit;
    std::uint8_t output_byte = 0;
    unsigned clock_index = 0;

    for (unsigned output_bit = 0; output_bit < output_bits; ++output_bit) {
        for (unsigned clock_in_bit = 0;
             clock_in_bit < kClocksPerOutputBit - 1; ++clock_in_bit) {
            clock(state, (clock_index & 1U) == 0U);
            ++clock_index;
        }
        output_byte = static_cast<std::uint8_t>(
            (output_byte << 1U) | state.output);
        clock(state, (clock_index & 1U) == 0U);
        ++clock_index;
    }
    return output_byte;
}

}  // namespace keysearcher::cmd05::detail
