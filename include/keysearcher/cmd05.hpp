/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Canonical portable CMD05 transform and fibre mapping.
 *
 * This interface owns the binary representations shared by reference tests,
 * optimized worker backends and server-side candidate verification. It performs
 * no allocation or I/O. Invalid fibre groups and ordinals are reported with
 * standard range exceptions.
 */
#ifndef KEYSEARCHER_CMD05_HPP
#define KEYSEARCHER_CMD05_HPP

#include <array>
#include <cstdint>

namespace keysearcher::cmd05 {

using Key = std::array<std::uint8_t, 7>;
using Output = std::array<std::uint8_t, 8>;

constexpr std::uint64_t kPairSumCount = 511;
constexpr std::uint64_t kMiddleByteCount = 256;
constexpr std::uint64_t kCanonicalGroupCount =
    kPairSumCount * kPairSumCount * kPairSumCount * kMiddleByteCount;
// Three mirrored byte-pair sums of 255 each provide 256 choices per pair.
constexpr std::uint32_t kMaximumFibreSize = 1U << 24U;

struct FibreCoordinates {
    std::uint16_t outer_sum;
    std::uint16_t middle_sum;
    std::uint16_t inner_sum;
    std::uint8_t centre_byte;
};

// Run the complete 24-round recovered CMD05 transform for one seven-byte key.
Output transform(const Key& key);

// Return the round-23 output byte shared by every key in the same fibre. This
// boundary lets optimized search backends skip the common expensive round.
std::uint8_t first_round_output(const Key& key);

// Return true only when the key produces the supplied campaign target.
bool verifies(const Key& key, const Output& target);

// Map between keys and the canonical mixed-radix fibre representation.
std::uint64_t encode_fibre_group(const Key& key);
FibreCoordinates decode_fibre_group(std::uint64_t group);
std::uint32_t fibre_size(std::uint64_t group);
std::uint32_t ordinal_for_key(const Key& key);
Key key_for_ordinal(std::uint64_t group, std::uint32_t ordinal);

// Return the exact number of candidates in canonical groups [0, group). The
// endpoint form accepts kCanonicalGroupCount and therefore also represents 2^56.
std::uint64_t candidate_prefix(std::uint64_t group);

// Return the exact candidate count in the half-open canonical group interval.
std::uint64_t candidate_count(std::uint64_t first_group,
                              std::uint64_t end_group);

}  // namespace keysearcher::cmd05

#endif
