/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side canonical fibre batch preparation with per-group round-23 caching.
 * Every candidate in one canonical fibre shares the same mirrored byte-pair
 * sums and centre byte, so round 23 (cmd05::first_round_output) produces one
 * shared byte across all work records belonging to that group.
 *
 * Centralising this logic in src/gpu prevents individual GPU providers from
 * drifting or recomputing round 23 per work record.
 */
#pragma once

#include "fibre_schedule.hpp"
#include "fibre_work.hpp"

#include <keysearcher/cmd05.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace keysearcher::gpu {

struct PreparedBatchSummary {
    std::uint64_t record_count = 0U;
    std::uint64_t candidate_count = 0U;
    std::uint64_t unique_group_count = 0U;
};

/* Pull bounded FibreWork batches from FibreWorkSource while caching round 23
 * across consecutive records and batches belonging to the same canonical
 * group. Callers may pass either a std::vector<FibreWork> or a preallocated
 * pinned host buffer. */
class FibreBatchPreparer {
public:
    explicit FibreBatchPreparer(const FibreDomain& domain) noexcept
        : domain_(domain)
    {
    }

    PreparedBatchSummary fill_host_cached(
        FibreWorkSource& source,
        FibreWork* output,
        std::size_t max_records,
        std::uint32_t max_candidates_per_record =
            std::numeric_limits<std::uint32_t>::max())
    {
        PreparedBatchSummary summary{};
        std::optional<std::uint64_t> batch_last_group;
        while (summary.record_count < max_records) {
            FibreWork record{};
            if (!source.next(&record, max_candidates_per_record)) {
                break;
            }
            if (!prepared_group_ || *prepared_group_ != record.group) {
                const cmd05::Key representative =
                    key_for_work_candidate(domain_, record, 0U);
                prepared_first_round_ =
                    cmd05::first_round_output(representative);
                prepared_group_ = record.group;
            }
            if (!batch_last_group || *batch_last_group != record.group) {
                ++summary.unique_group_count;
                batch_last_group = record.group;
            }
            record.first_round_output = prepared_first_round_;
            output[summary.record_count] = record;
            ++summary.record_count;
            summary.candidate_count += record.candidate_count;
        }
        return summary;
    }

    PreparedBatchSummary fill_host_cached(
        FibreWorkSource& source,
        std::vector<FibreWork>& output,
        std::size_t max_records,
        std::uint32_t max_candidates_per_record =
            std::numeric_limits<std::uint32_t>::max())
    {
        output.resize(max_records);
        const PreparedBatchSummary summary = fill_host_cached(
            source, output.data(), max_records, max_candidates_per_record);
        output.resize(static_cast<std::size_t>(summary.record_count));
        return summary;
    }

private:
    const FibreDomain& domain_;
    std::optional<std::uint64_t> prepared_group_;
    std::uint8_t prepared_first_round_ = 0U;
};

}  // namespace keysearcher::gpu
