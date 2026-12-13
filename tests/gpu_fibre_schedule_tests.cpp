/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-only checks for provider-neutral GPU work-record generation. These
 * compare the private packed pair representation with the canonical CMD05
 * group/ordinal mapping without requiring a GPU device.
 */
#include "gpu/fibre_schedule.hpp"

#include <keysearcher/cmd05.hpp>

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace {

bool check_group(std::uint64_t group, std::uint32_t maximum)
{
    const keysearcher::gpu::FibreDomain domain =
        keysearcher::gpu::build_fibre_domain(
            keysearcher::gpu::full_byte_positions());
    keysearcher::gpu::FibreWorkSource source(domain, group, 1U);
    keysearcher::gpu::FibreWork work{};
    if (!source.next(&work, maximum)) {
        std::cerr << "GPU scheduler produced no work for group " << group
                  << '\n';
        return false;
    }
    const std::uint32_t expected_count = std::min(
        maximum, std::min(keysearcher::cmd05::fibre_size(group), 4096U));
    if (work.group != group || work.first_candidate != 0U ||
        work.candidate_count != expected_count) {
        std::cerr << "GPU work boundary mismatch for group " << group << '\n';
        return false;
    }
    for (std::uint32_t local : {0U, expected_count - 1U}) {
        const keysearcher::cmd05::Key expected =
            keysearcher::cmd05::key_for_ordinal(group, local);
        if (keysearcher::gpu::key_for_work_candidate(
                domain, work, local) != expected) {
            std::cerr << "GPU work key mismatch for group " << group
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
