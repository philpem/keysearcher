/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Portable CPU backend. This intentionally uses the auditable reference
 * transform for the first networked vertical slice. An optimized backend can
 * replace the inner loop without changing work-unit or callback semantics.
 */
#include <keysearcher/cpu_search.hpp>

#ifdef KEYSEARCHER_HAVE_AVX2_BITSLICE
#include "cpu_cmd05_bitslice.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace keysearcher {
namespace {

void ignore_candidate(const cmd05::Key&)
{
}

#ifdef KEYSEARCHER_HAVE_AVX2_BITSLICE
void search_fibre_bitsliced(std::uint64_t group, const cmd05::Output& target,
                            const CandidateCallback& candidate_callback,
                            SearchResult& result)
{
    std::uint8_t keys[CMD05_BITSLICE_CANDIDATES][CMD05_KEY_BYTES]{};
    const std::uint32_t fibre_candidates = cmd05::fibre_size(group);
    const cmd05::Key representative = cmd05::key_for_ordinal(group, 0U);
    const std::uint8_t common_first_round =
        cmd05::first_round_output(representative);

    for (std::uint32_t first = 0; first < fibre_candidates;
         first += CMD05_BITSLICE_CANDIDATES) {
        const unsigned candidate_count = static_cast<unsigned>(std::min(
            fibre_candidates - first,
            static_cast<std::uint32_t>(CMD05_BITSLICE_CANDIDATES)));
        for (unsigned candidate = 0; candidate < candidate_count; ++candidate) {
            const cmd05::Key key =
                cmd05::key_for_ordinal(group, first + candidate);
            std::memcpy(keys[candidate], key.data(), key.size());
        }
        result.candidates_tested += candidate_count;
        unsigned searched = 0;
        while (searched < candidate_count) {
            const int relative_match = cmd05_bitslice_verify_after_first_round(
                keys + searched, candidate_count - searched, common_first_round,
                target.data());
            if (relative_match == CMD05_BITSLICE_NO_MATCH) {
                break;
            }
            const unsigned candidate =
                searched + static_cast<unsigned>(relative_match);
            cmd05::Key key{};
            std::memcpy(key.data(), keys[candidate], key.size());
            if (!cmd05::verifies(key, target)) {
                throw std::runtime_error(
                    "optimized CPU backend disagrees with reference verifier");
            }
            ++result.candidates_found;
            candidate_callback(key);
            searched = candidate + 1U;
        }
    }
}
#endif

}  // namespace

SearchResult search_cpu(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback)
{
    if (end_group < first_group || end_group > cmd05::kCanonicalGroupCount) {
        throw std::out_of_range("CPU search fibre interval is invalid");
    }

    SearchResult result{};
#ifdef KEYSEARCHER_HAVE_AVX2_BITSLICE
    if (__builtin_cpu_supports("avx2") == 0) {
        throw std::runtime_error("CPU search backend requires AVX2 support");
    }
    for (std::uint64_t group = first_group; group < end_group; ++group) {
        search_fibre_bitsliced(group, target, candidate_callback, result);
        if (progress_callback) {
            progress_callback(group - first_group + 1U);
        }
    }
#else
    for (std::uint64_t group = first_group; group < end_group; ++group) {
        const std::uint32_t candidates = cmd05::fibre_size(group);
        for (std::uint32_t ordinal = 0; ordinal < candidates; ++ordinal) {
            const cmd05::Key key = cmd05::key_for_ordinal(group, ordinal);
            ++result.candidates_tested;
            if (cmd05::verifies(key, target)) {
                ++result.candidates_found;
                candidate_callback(key);
            }
        }
        if (progress_callback) {
            progress_callback(group - first_group + 1U);
        }
    }
#endif
    return result;
}

std::uint64_t benchmark_cpu()
{
    constexpr std::uint64_t kBenchmarkGroup = 0x12F684C26ULL;
    const cmd05::Output impossible_target = {
        0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
    };
    const auto start = std::chrono::steady_clock::now();
    const SearchResult result = search_cpu(
        kBenchmarkGroup, kBenchmarkGroup + 1U, impossible_target,
        ignore_candidate);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    if (nanoseconds <= 0) {
        throw std::runtime_error("CPU benchmark clock did not advance");
    }
    const std::uint64_t rate =
        result.candidates_tested * 1000000000ULL /
        static_cast<std::uint64_t>(nanoseconds);
    return rate == 0U ? 1U : rate;
}

namespace {

class CpuBackend final : public SearchBackend {
public:
    std::string_view kind() const noexcept override
    {
        return "cpu";
    }

    std::uint64_t benchmark() const override
    {
        return benchmark_cpu();
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback) const override
    {
        return search_cpu(first_group, end_group, target, candidate_callback,
                          progress_callback);
    }
};

}  // namespace

std::unique_ptr<SearchBackend> make_cpu_backend()
{
    return std::make_unique<CpuBackend>();
}

}  // namespace keysearcher
