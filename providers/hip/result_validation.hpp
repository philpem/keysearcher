/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host validation for untrusted match records copied from a HIP device.
 * Records must identify unique candidates from the launched batch and carry
 * the exact key implied by the canonical fibre mapping. Target verification
 * and aggregate count checks belong to the generic provider adapter.
 */
#pragma once

#include "../../src/gpu/fibre_schedule.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace keysearcher::hip_provider {

struct MatchOrder {
    bool operator()(const gpu::FibreMatch& left,
                    const gpu::FibreMatch& right) const
    {
        return std::pair{left.group, left.candidate} <
               std::pair{right.group, right.candidate};
    }
};

inline std::vector<cmd05::Key> validate_matches(
    const gpu::FibreDomain& domain, const std::vector<gpu::FibreWork>& work,
    gpu::FibreMatch* matches, std::uint64_t match_count)
{
    std::sort(matches, matches + match_count, MatchOrder{});

    std::vector<cmd05::Key> keys;
    keys.reserve(static_cast<std::size_t>(match_count));
    for (std::uint64_t index = 0U; index < match_count; ++index) {
        const gpu::FibreMatch& match = matches[index];
        if (index != 0U && match.group == matches[index - 1U].group &&
            match.candidate == matches[index - 1U].candidate) {
            throw std::runtime_error("HIP returned a duplicate match");
        }
        auto record = work.begin();
        while (record != work.end()) {
            const std::uint64_t record_end =
                static_cast<std::uint64_t>(record->first_candidate) +
                record->candidate_count;
            if (record->group == match.group &&
                match.candidate >= record->first_candidate &&
                match.candidate < record_end) {
                break;
            }
            ++record;
        }
        if (record == work.end()) {
            throw std::runtime_error(
                "HIP returned a match outside the launched work records");
        }
        const cmd05::Key expected_key = gpu::key_for_work_candidate(
            domain, *record, match.candidate - record->first_candidate);
        cmd05::Key returned_key{};
        std::copy(std::begin(match.key), std::end(match.key),
                  returned_key.begin());
        if (returned_key != expected_key) {
            throw std::runtime_error(
                "HIP match disagrees with canonical key reconstruction");
        }
        keys.push_back(returned_key);
    }
    return keys;
}

}  // namespace keysearcher::hip_provider
