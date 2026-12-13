/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CPU backend for complete canonical fibre intervals. Linux x86-64 builds use
 * the AVX2 bitsliced verifier; other builds retain the auditable reference
 * transform. Configured worker threads search separate fibres concurrently,
 * while the coordinator publishes candidates and progress in group order.
 */
#include <keysearcher/cpu_search.hpp>

#ifdef KEYSEARCHER_HAVE_AVX2_BITSLICE
#include "cpu_cmd05_bitslice.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace keysearcher {
namespace {

void ignore_candidate(const cmd05::Key&)
{
}

struct FibreSearchResult {
    SearchResult totals{};
    std::vector<cmd05::Key> candidates;
};

#ifdef KEYSEARCHER_HAVE_AVX2_BITSLICE
void search_fibre_bitsliced(std::uint64_t group, const cmd05::Output& target,
                            FibreSearchResult& result)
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
        result.totals.candidates_tested += candidate_count;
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
            ++result.totals.candidates_found;
            result.candidates.push_back(key);
            searched = candidate + 1U;
        }
    }
}
#endif

FibreSearchResult search_one_fibre(std::uint64_t group,
                                   const cmd05::Output& target)
{
    FibreSearchResult result;
#ifdef KEYSEARCHER_HAVE_AVX2_BITSLICE
    search_fibre_bitsliced(group, target, result);
#else
    const std::uint32_t candidates = cmd05::fibre_size(group);
    for (std::uint32_t ordinal = 0; ordinal < candidates; ++ordinal) {
        const cmd05::Key key = cmd05::key_for_ordinal(group, ordinal);
        ++result.totals.candidates_tested;
        if (cmd05::verifies(key, target)) {
            ++result.totals.candidates_found;
            result.candidates.push_back(key);
        }
    }
#endif
    return result;
}

void consume_fibre_result(FibreSearchResult fibre,
                          const CandidateCallback& candidate_callback,
                          SearchResult& total)
{
    total.candidates_tested += fibre.totals.candidates_tested;
    total.candidates_found += fibre.totals.candidates_found;
    if (candidate_callback) {
        for (const cmd05::Key& key : fibre.candidates) {
            candidate_callback(key);
        }
    }
}

}  // namespace

SearchResult search_cpu(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        unsigned thread_count)
{
    if (end_group < first_group || end_group > cmd05::kCanonicalGroupCount) {
        throw std::out_of_range("CPU search fibre interval is invalid");
    }
    if (thread_count == 0U) {
        throw std::invalid_argument("CPU search thread count must be positive");
    }

    SearchResult result{};
#ifdef KEYSEARCHER_HAVE_AVX2_BITSLICE
    if (__builtin_cpu_supports("avx2") == 0) {
        throw std::runtime_error("CPU search backend requires AVX2 support");
    }
#endif

    /* A batch contains at most one complete fibre per CPU thread. Results are
     * joined and consumed in group order, keeping candidate reporting and the
     * durable progress callback single-threaded. A failure before the join may
     * repeat work after restart, but cannot checkpoint across an unfinished
     * fibre. */
    for (std::uint64_t batch_first = first_group; batch_first < end_group;) {
        const std::uint64_t remaining = end_group - batch_first;
        const unsigned batch_size = static_cast<unsigned>(std::min<std::uint64_t>(
            remaining, static_cast<std::uint64_t>(thread_count)));

        if (batch_size == 1U) {
            consume_fibre_result(search_one_fibre(batch_first, target),
                                 candidate_callback, result);
        } else {
            std::vector<std::future<FibreSearchResult>> searches;
            searches.reserve(batch_size);
            for (unsigned offset = 0; offset < batch_size; ++offset) {
                searches.push_back(std::async(
                    std::launch::async, search_one_fibre,
                    batch_first + static_cast<std::uint64_t>(offset),
                    std::cref(target)));
            }
            for (std::future<FibreSearchResult>& search : searches) {
                consume_fibre_result(search.get(), candidate_callback, result);
            }
        }

        batch_first += batch_size;
        if (progress_callback) {
            progress_callback(batch_first - first_group);
        }
    }
    return result;
}

std::uint64_t benchmark_cpu(unsigned thread_count)
{
    constexpr std::uint64_t kBenchmarkGroup = 0x12F684C26ULL;
    const cmd05::Output impossible_target = {
        0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
    };
    const auto start = std::chrono::steady_clock::now();
    const SearchResult result = search_cpu(
        kBenchmarkGroup, kBenchmarkGroup + thread_count, impossible_target,
        ignore_candidate, {}, thread_count);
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
    explicit CpuBackend(unsigned thread_count)
        : thread_count_(thread_count),
          configuration_fingerprint_(
              "cpu-avx2-bitslice-v1.threads-" + std::to_string(thread_count))
    {
        if (thread_count_ == 0U) {
            throw std::invalid_argument("CPU backend thread count must be positive");
        }
    }

    std::string_view kind() const noexcept override
    {
        return "cpu";
    }

    std::string_view backend_version() const noexcept override
    {
        return "cpu-avx2-bitslice-v1";
    }

    std::string_view configuration_fingerprint() const noexcept override
    {
        return configuration_fingerprint_;
    }

    std::uint64_t benchmark() const override
    {
        return benchmark_cpu(thread_count_);
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback) const override
    {
        return search_cpu(first_group, end_group, target, candidate_callback,
                          progress_callback, thread_count_);
    }

private:
    unsigned thread_count_;
    std::string configuration_fingerprint_;
};

}  // namespace

std::unique_ptr<SearchBackend> make_cpu_backend(unsigned thread_count)
{
    return std::make_unique<CpuBackend>(thread_count);
}

}  // namespace keysearcher
