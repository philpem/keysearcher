/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Provider-neutral host scheduler for bounded CMD05 fibre work. It owns the
 * pair-choice table and canonical mapping used by all GPU providers.
 */
#pragma once

#include "fibre_work.hpp"

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <vector>

namespace keysearcher::gpu {

struct PairSumChoices {
    std::uint16_t sum;
    std::uint16_t count;
    std::uint32_t offset;
};

struct FibreDomain {
    std::vector<std::uint16_t> pair_choices;
    std::vector<PairSumChoices> sums[3];
    std::vector<std::uint8_t> middle_bytes;
    std::uint64_t group_count = 0;
    std::uint64_t candidate_count = 0;
};

class FibreWorkSource {
public:
    FibreWorkSource(const FibreDomain& domain, std::uint64_t first_group,
                    std::uint64_t group_count);

    std::uint64_t completed_groups() const;
    bool next(FibreWork* work, std::uint32_t maximum_candidates);

private:
    static constexpr std::uint32_t kCandidatesPerWork = 4096;

    const FibreDomain& domain_;
    std::uint64_t first_group_;
    std::uint64_t group_;
    std::uint64_t end_group_;
    std::uint32_t offset_ = 0;
};

FibreDomain build_fibre_domain(
    const std::vector<std::vector<std::uint8_t>>& positions);
std::vector<std::vector<std::uint8_t>> full_byte_positions();
std::uint64_t canonical_group_number(std::uint16_t sum0,
                                     std::uint16_t sum1,
                                     std::uint16_t sum2,
                                     std::uint8_t middle);
cmd05::Key key_for_work_candidate(const FibreDomain& domain,
                                  const FibreWork& work,
                                  std::uint32_t local_candidate);

}  // namespace keysearcher::gpu
