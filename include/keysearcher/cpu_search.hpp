/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable exhaustive CPU search over canonical complete-fibre intervals.
 * Candidate callbacks run synchronously and may report more than one matching
 * key; the search deliberately continues because a CMD05 target can collide.
 */
#ifndef KEYSEARCHER_CPU_SEARCH_HPP
#define KEYSEARCHER_CPU_SEARCH_HPP

#include <keysearcher/search_backend.hpp>

#include <cstdint>

namespace keysearcher {

// Search every candidate in [first_group, end_group) exactly once.
SearchResult search_cpu(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback = {});

// Measure the portable backend using a representative complete fibre.
std::uint64_t benchmark_cpu();

}  // namespace keysearcher

#endif
