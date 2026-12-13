/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-only checks for CUDA work-record generation. These compare the private
 * packed pair representation with the canonical CMD05 group/ordinal mapping,
 * so scheduling errors are detected without requiring a CUDA device.
 */
#include "cuda/internal.hpp"

#include <keysearcher/cmd05.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace {

keysearcher::cmd05::Key unpack_key(
    const keysearcher::cuda::FibreDomain& domain,
    const keysearcher::cuda::FibreWork& work, std::uint32_t local)
{
    std::uint32_t ordinal = work.first_candidate + local;
    keysearcher::cmd05::Key key{};
    for (unsigned pair = 0; pair < 3; ++pair) {
        const std::uint32_t choice = ordinal % work.pair_count[pair];
        ordinal /= work.pair_count[pair];
        const std::uint16_t packed =
            domain.pair_choices[work.pair_offset[pair] + choice];
        key[pair] = static_cast<std::uint8_t>(packed);
        key[6U - pair] = static_cast<std::uint8_t>(packed >> 8U);
    }
    key[3] = work.middle_byte;
    return key;
}

bool check_group(std::uint64_t group, std::uint32_t maximum)
{
    const keysearcher::cuda::FibreDomain domain =
        keysearcher::cuda::build_fibre_domain(
            keysearcher::cuda::full_byte_positions());
    keysearcher::cuda::FibreWorkSource source(domain, group, 1U);
    keysearcher::cuda::FibreWork work{};
    if (!source.next(&work, maximum)) {
        std::cerr << "CUDA scheduler produced no work for group " << group
                  << '\n';
        return false;
    }
    const std::uint32_t expected_count = std::min(
        maximum, std::min(keysearcher::cmd05::fibre_size(group), 4096U));
    if (work.group != group || work.first_candidate != 0U ||
        work.candidate_count != expected_count) {
        std::cerr << "CUDA work boundary mismatch for group " << group << '\n';
        return false;
    }
    for (std::uint32_t local : {0U, expected_count - 1U}) {
        const keysearcher::cmd05::Key expected =
            keysearcher::cmd05::key_for_ordinal(group, local);
        if (unpack_key(domain, work, local) != expected) {
            std::cerr << "CUDA work key mismatch for group " << group
                      << ", ordinal " << local << '\n';
            return false;
        }
    }
    return true;
}

}  // namespace

int main()
{
    constexpr std::uint64_t kKnownGroup = UINT64_C(0x12F684C26);
    constexpr std::uint64_t kLargestGroup =
        (((UINT64_C(255) * 511U) + 255U) * 511U + 255U) * 256U;
    const std::uint64_t final_group =
        keysearcher::cmd05::kCanonicalGroupCount - 1U;
    if (!check_group(0U, 1U) || !check_group(kKnownGroup, 37U) ||
        !check_group(kLargestGroup, 4096U) ||
        !check_group(final_group, 1U)) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
