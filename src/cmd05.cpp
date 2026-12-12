/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Canonical CMD05 transform and mixed-radix fibre mapping. The cipher structure
 * follows the recovered reference verifier; this file deliberately favors an
 * auditable implementation over search throughput.
 */
#include <keysearcher/cmd05.hpp>

#include "nlf.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace keysearcher::cmd05 {
namespace {

constexpr std::array<std::uint8_t, 24> kRoundRotations = {
    1, 6, 2, 5, 1, 4, 0, 3, 6, 4, 0, 2,
    1, 0, 2, 5, 1, 3, 4, 3, 6, 5, 5, 2,
};
constexpr std::array<std::uint8_t, 24> kRoundModes = {
    0xE1, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0xE1,
};

std::uint16_t pair_count(std::uint16_t sum)
{
    return sum < 256U ? static_cast<std::uint16_t>(sum + 1U)
                      : static_cast<std::uint16_t>(511U - sum);
}

std::uint16_t pair_base(std::uint16_t sum)
{
    return sum > 255U ? static_cast<std::uint16_t>(sum - 255U) : 0U;
}

std::uint64_t pair_prefix(std::uint16_t sum)
{
    if (sum <= 256U) {
        return static_cast<std::uint64_t>(sum) * (sum + 1U) / 2U;
    }
    const std::uint64_t tail_length = 511U - sum;
    return 65536U - tail_length * (tail_length + 1U) / 2U;
}

std::uint8_t run_round(const Key& key, Output& state, unsigned round)
{
    std::array<std::uint8_t, 8> nlf_input{};
    std::uint16_t sum = 0;
    const unsigned rotation = kRoundRotations.at(round);

    for (unsigned index = 0; index < key.size(); ++index) {
        sum = static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(key[index]) +
            static_cast<std::uint16_t>(state[6U - index]) +
            static_cast<std::uint16_t>(sum >> 8U));
        nlf_input[(rotation + index + 1U) % 7U] =
            static_cast<std::uint8_t>(sum & 0xFFU);
    }
    nlf_input[(rotation + 1U) % 7U] = static_cast<std::uint8_t>(
        nlf_input[(rotation + 1U) % 7U] + (sum >> 8U));
    for (unsigned index = 0; index < 7U; ++index) {
        nlf_input[7] = static_cast<std::uint8_t>(
            nlf_input[7] ^ nlf_input[index]);
    }

    const std::uint8_t oldest_state = state[7];
    for (std::size_t index = state.size() - 1; index > 0; --index) {
        state[index] = state[index - 1];
    }
    state[0] = static_cast<std::uint8_t>(
        detail::run_nlf(nlf_input, kRoundModes.at(round)) ^ oldest_state);
    return state[0];
}

}  // namespace

Output transform(const Key& key)
{
    Output state{};
    std::copy(key.begin(), key.end(), state.begin());
    for (int round = 23; round >= 0; --round) {
        run_round(key, state, static_cast<unsigned>(round));
    }
    return state;
}

std::uint8_t first_round_output(const Key& key)
{
    Output state{};
    std::copy(key.begin(), key.end(), state.begin());
    return run_round(key, state, 23U);
}

bool verifies(const Key& key, const Output& target)
{
    return transform(key) == target;
}

std::uint64_t encode_fibre_group(const Key& key)
{
    const std::uint64_t outer_sum =
        static_cast<std::uint64_t>(key[0]) + key[6];
    const std::uint64_t middle_sum =
        static_cast<std::uint64_t>(key[1]) + key[5];
    const std::uint64_t inner_sum =
        static_cast<std::uint64_t>(key[2]) + key[4];
    return (((outer_sum * kPairSumCount) + middle_sum) * kPairSumCount +
            inner_sum) * kMiddleByteCount + key[3];
}

FibreCoordinates decode_fibre_group(std::uint64_t group)
{
    if (group >= kCanonicalGroupCount) {
        throw std::out_of_range("CMD05 fibre group is outside canonical range");
    }
    FibreCoordinates coordinates{};
    coordinates.centre_byte = static_cast<std::uint8_t>(group & 0xFFU);
    group >>= 8U;
    coordinates.inner_sum = static_cast<std::uint16_t>(group % kPairSumCount);
    group /= kPairSumCount;
    coordinates.middle_sum = static_cast<std::uint16_t>(group % kPairSumCount);
    group /= kPairSumCount;
    coordinates.outer_sum = static_cast<std::uint16_t>(group);
    return coordinates;
}

std::uint32_t fibre_size(std::uint64_t group)
{
    const FibreCoordinates coordinates = decode_fibre_group(group);
    return static_cast<std::uint32_t>(pair_count(coordinates.outer_sum)) *
           static_cast<std::uint32_t>(pair_count(coordinates.middle_sum)) *
           static_cast<std::uint32_t>(pair_count(coordinates.inner_sum));
}

std::uint32_t ordinal_for_key(const Key& key)
{
    const FibreCoordinates coordinates =
        decode_fibre_group(encode_fibre_group(key));
    const std::uint32_t outer_count = pair_count(coordinates.outer_sum);
    const std::uint32_t middle_count = pair_count(coordinates.middle_sum);
    const std::uint32_t outer_choice =
        static_cast<std::uint32_t>(key[0]) - pair_base(coordinates.outer_sum);
    const std::uint32_t middle_choice =
        static_cast<std::uint32_t>(key[1]) - pair_base(coordinates.middle_sum);
    const std::uint32_t inner_choice =
        static_cast<std::uint32_t>(key[2]) - pair_base(coordinates.inner_sum);
    return outer_choice + outer_count *
           (middle_choice + middle_count * inner_choice);
}

Key key_for_ordinal(std::uint64_t group, std::uint32_t ordinal)
{
    const FibreCoordinates coordinates = decode_fibre_group(group);
    if (ordinal >= fibre_size(group)) {
        throw std::out_of_range("CMD05 ordinal is outside its fibre");
    }

    Key key{};
    const std::array<std::uint16_t, 3> sums = {
        coordinates.outer_sum,
        coordinates.middle_sum,
        coordinates.inner_sum,
    };
    for (std::size_t pair = 0; pair < sums.size(); ++pair) {
        const std::uint32_t choices = pair_count(sums[pair]);
        const std::uint32_t choice = ordinal % choices;
        ordinal /= choices;
        const std::uint32_t low = pair_base(sums[pair]) + choice;
        key[pair] = static_cast<std::uint8_t>(low);
        key[6U - pair] = static_cast<std::uint8_t>(sums[pair] - low);
    }
    key[3] = coordinates.centre_byte;
    return key;
}

std::uint64_t candidate_prefix(std::uint64_t group)
{
    if (group > kCanonicalGroupCount) {
        throw std::out_of_range("CMD05 fibre endpoint is outside canonical range");
    }
    if (group == kCanonicalGroupCount) {
        return 1ULL << 56U;
    }

    const FibreCoordinates coordinates = decode_fibre_group(group);
    const std::uint64_t outer_count = pair_count(coordinates.outer_sum);
    const std::uint64_t middle_count = pair_count(coordinates.middle_sum);
    const std::uint64_t inner_count = pair_count(coordinates.inner_sum);

    constexpr std::uint64_t kAllBytePairs = 65536U;
    std::uint64_t candidates =
        pair_prefix(coordinates.outer_sum) * kAllBytePairs * kAllBytePairs *
        kMiddleByteCount;
    candidates += outer_count * pair_prefix(coordinates.middle_sum) *
                  kAllBytePairs * kMiddleByteCount;
    candidates += outer_count * middle_count *
                  pair_prefix(coordinates.inner_sum) * kMiddleByteCount;
    candidates += outer_count * middle_count * inner_count *
                  coordinates.centre_byte;
    return candidates;
}

std::uint64_t candidate_count(std::uint64_t first_group,
                              std::uint64_t end_group)
{
    if (end_group < first_group) {
        throw std::out_of_range("CMD05 fibre interval has reversed endpoints");
    }
    return candidate_prefix(end_group) - candidate_prefix(first_group);
}

}  // namespace keysearcher::cmd05
