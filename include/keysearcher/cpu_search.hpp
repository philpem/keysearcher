/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable exhaustive CPU search over canonical complete-fibre intervals.
 * Candidate callbacks run synchronously and may report more than one matching
 * key; the search deliberately continues because a CMD05 target can collide.
 */
#ifndef KEYSEARCHER_CPU_SEARCH_HPP
#define KEYSEARCHER_CPU_SEARCH_HPP

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <functional>

namespace keysearcher {

using CandidateCallback = std::function<void(const cmd05::Key&)>;
using ProgressCallback = std::function<void(std::uint64_t groups_completed)>;

struct SearchResult {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

// Search every candidate in [first_group, end_group) exactly once.
SearchResult search_cpu(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback = {});

// Measure the portable backend using a representative complete fibre.
std::uint64_t benchmark_cpu();

}  // namespace keysearcher

#endif
