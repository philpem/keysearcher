/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Exhaustive CPU search over canonical complete-fibre intervals. Candidate and
 * progress callbacks run synchronously on the coordinating thread and may
 * report more than one matching key; the search deliberately continues because
 * a CMD05 target can collide.
 */
#ifndef KEYSEARCHER_CPU_SEARCH_HPP
#define KEYSEARCHER_CPU_SEARCH_HPP

#include <keysearcher/search_backend.hpp>

#include <cstdint>

namespace keysearcher {

enum class CpuImplementation {
    sse2,
    avx2,
};

// Search every candidate in [first_group, end_group) exactly once. Threads own
// independent fibres; callbacks are emitted in complete contiguous batches.
SearchResult search_cpu(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback = {},
                        unsigned thread_count = 1U);

// Search one fibre by dividing its candidate ordinals among threads. This is
// intended for recovering exact keys after an accelerator reports a matching
// fibre; every SIMD match is checked again with the scalar reference verifier.
SearchResult search_fibre_cpu(std::uint64_t group,
                              const cmd05::Output& target,
                              const CandidateCallback& candidate_callback,
                              unsigned thread_count = 1U);

// Measure aggregate throughput using one bounded representative sample per
// configured CPU thread.
std::uint64_t benchmark_cpu(unsigned thread_count = 1U);

/* Construct an explicitly selected x86 CPU implementation for release
 * conformance testing. Normal workers continue to use make_cpu_backend() and
 * automatic runtime selection. Unsupported implementations fail explicitly. */
std::unique_ptr<SearchBackend> make_cpu_backend_for_qualification(
    unsigned thread_count, CpuImplementation implementation,
    bool idle_priority = false);

}  // namespace keysearcher

#endif
