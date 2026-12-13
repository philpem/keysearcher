/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side construction and streaming of bounded GPU fibre work records.
 * A fibre fixes the sums of mirrored key-byte pairs plus the centre byte;
 * those values determine CMD05 round 23 and let the GPU share that round.
 */
#include "fibre_schedule.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace keysearcher::gpu {
namespace {

std::uint64_t checked_product(std::uint64_t left, std::uint64_t right,
                              const char* description)
{
    if (right != 0 && left > std::numeric_limits<std::uint64_t>::max() / right) {
        throw std::runtime_error(std::string(description) +
                                 " overflows 64 bits");
    }
    return left * right;
}

void add_byte_range(std::vector<std::uint8_t>& destination, unsigned first,
                    unsigned last)
{
    for (unsigned value = first; value <= last; ++value) {
        destination.push_back(static_cast<std::uint8_t>(value));
    }
}

}  // namespace

FibreDomain build_fibre_domain(
    const std::vector<std::vector<std::uint8_t>>& positions)
{
    if (positions.size() != 7) {
        throw std::runtime_error("fibre domain requires seven key positions");
    }

    FibreDomain domain;
    static constexpr int kFirstPosition[3] = {0, 1, 2};
    static constexpr int kSecondPosition[3] = {6, 5, 4};

    for (int pair = 0; pair < 3; ++pair) {
        std::vector<std::uint16_t> buckets[511];
        const auto& first = positions[static_cast<std::size_t>(
            kFirstPosition[pair])];
        const auto& second = positions[static_cast<std::size_t>(
            kSecondPosition[pair])];

        for (const std::uint8_t low : first) {
            for (const std::uint8_t high : second) {
                const unsigned sum = static_cast<unsigned>(low) + high;
                buckets[sum].push_back(static_cast<std::uint16_t>(
                    low | (static_cast<std::uint16_t>(high) << 8U)));
            }
        }

        for (unsigned sum = 0; sum <= 510; ++sum) {
            if (buckets[sum].empty()) {
                continue;
            }
            if (buckets[sum].size() >
                std::numeric_limits<std::uint16_t>::max()) {
                throw std::runtime_error("too many byte pairs for one sum");
            }
            const PairSumChoices choices = {
                static_cast<std::uint16_t>(sum),
                static_cast<std::uint16_t>(buckets[sum].size()),
                static_cast<std::uint32_t>(domain.pair_choices.size()),
            };
            domain.sums[pair].push_back(choices);
            domain.pair_choices.insert(domain.pair_choices.end(),
                                        buckets[sum].begin(),
                                        buckets[sum].end());
        }
    }

    domain.middle_bytes = positions[3];
    domain.group_count = domain.middle_bytes.size();
    for (int pair = 0; pair < 3; ++pair) {
        domain.group_count = checked_product(
            domain.group_count, domain.sums[pair].size(),
            "fibre group count");
    }

    domain.candidate_count = 1;
    for (const auto& position : positions) {
        domain.candidate_count = checked_product(
            domain.candidate_count, position.size(), "fibre candidate count");
    }
    return domain;
}

std::vector<std::vector<std::uint8_t>> full_byte_positions()
{
    std::vector<std::vector<std::uint8_t>> positions(7);
    for (auto& position : positions) {
        add_byte_range(position, 0x00, 0xFF);
    }
    return positions;
}

std::uint64_t canonical_group_number(std::uint16_t sum0,
                                     std::uint16_t sum1,
                                     std::uint16_t sum2,
                                     std::uint8_t middle)
{
    std::uint64_t group = sum0;
    group = group * 511U + sum1;
    group = group * 511U + sum2;
    return group * 256U + middle;
}

FibreWorkSource::FibreWorkSource(const FibreDomain& domain,
                                 std::uint64_t first_group,
                                 std::uint64_t group_count)
    : domain_(domain),
      first_group_(first_group),
      group_(first_group),
      end_group_(0)
{
    if (first_group > domain.group_count ||
        group_count > domain.group_count - first_group) {
        throw std::runtime_error("fibre group range is outside the domain");
    }
    end_group_ = first_group + group_count;
}

std::uint64_t FibreWorkSource::completed_groups() const
{
    return group_ - first_group_;
}

bool FibreWorkSource::next(FibreWork* work,
                           std::uint32_t maximum_candidates)
{
    if (group_ >= end_group_ || maximum_candidates == 0) {
        return false;
    }

    std::uint64_t index = group_;
    const std::size_t middle_index = static_cast<std::size_t>(
        index % domain_.middle_bytes.size());
    index /= domain_.middle_bytes.size();
    const std::size_t sum2_index = static_cast<std::size_t>(
        index % domain_.sums[2].size());
    index /= domain_.sums[2].size();
    const std::size_t sum1_index = static_cast<std::size_t>(
        index % domain_.sums[1].size());
    index /= domain_.sums[1].size();
    const std::size_t sum0_index = static_cast<std::size_t>(index);

    const PairSumChoices& sum0 = domain_.sums[0][sum0_index];
    const PairSumChoices& sum1 = domain_.sums[1][sum1_index];
    const PairSumChoices& sum2 = domain_.sums[2][sum2_index];
    const std::uint8_t middle = domain_.middle_bytes[middle_index];
    const std::uint32_t fibre_size =
        static_cast<std::uint32_t>(sum0.count) * sum1.count * sum2.count;

    const std::uint32_t remaining = fibre_size - offset_;
    std::uint32_t count = std::min(remaining, maximum_candidates);
    count = std::min(count, kCandidatesPerWork);

    std::memset(work, 0, sizeof(*work));
    work->group = canonical_group_number(sum0.sum, sum1.sum, sum2.sum, middle);
    work->first_candidate = offset_;
    work->pair_offset[0] = sum0.offset;
    work->pair_offset[1] = sum1.offset;
    work->pair_offset[2] = sum2.offset;
    work->pair_count[0] = sum0.count;
    work->pair_count[1] = sum1.count;
    work->pair_count[2] = sum2.count;
    work->candidate_count = static_cast<std::uint16_t>(count);
    work->middle_byte = middle;

    offset_ += count;
    if (offset_ == fibre_size) {
        offset_ = 0;
        ++group_;
    }
    return true;
}

cmd05::Key key_for_work_candidate(const FibreDomain& domain,
                                  const FibreWork& work,
                                  std::uint32_t local_candidate)
{
    if (local_candidate >= work.candidate_count) {
        throw std::out_of_range("GPU work candidate is outside its record");
    }
    std::uint32_t ordinal = work.first_candidate + local_candidate;
    cmd05::Key key{};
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

}  // namespace keysearcher::gpu
