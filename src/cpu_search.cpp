/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CPU backend for complete canonical fibre intervals. x86-64 builds
 * select AVX2 or baseline SSE2 word-bitslicing at runtime; other builds retain
 * the auditable reference transform. Ordinary CPU workers assign complete
 * fibres to threads so checkpoints remain contiguous. A single-fibre backend
 * request instead divides that fibre by ordinal, which lets release
 * conformance and FPGA candidate recovery use every configured thread. Both
 * paths publish independently reference-verified candidates in ordinal order.
 */
#include <keysearcher/cpu_search.hpp>

#ifdef KEYSEARCHER_HAVE_PLATFORM
#include "platform.hpp"
#endif
#ifdef KEYSEARCHER_HAVE_X86_BITSLICE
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

struct FibreSearchResult {
    SearchResult totals{};
    std::vector<cmd05::Key> candidates;
};

struct CpuSearchImplementation {
    std::string_view version;
#ifdef KEYSEARCHER_HAVE_X86_BITSLICE
    using BitsliceVerify = int (*)(const std::uint8_t (*)[CMD05_KEY_BYTES],
                                   unsigned, std::uint8_t,
                                   const std::uint8_t*);
    unsigned batch_size;
    BitsliceVerify verify;
#endif
};

void apply_cpu_search_priority(bool idle_priority)
{
#ifdef KEYSEARCHER_HAVE_PLATFORM
    platform::apply_cpu_priority(idle_priority);
#else
    if (idle_priority) {
        throw std::runtime_error(
            "idle CPU priority is unavailable on this platform");
    }
#endif
}

const CpuSearchImplementation& automatic_cpu_implementation()
{
#ifdef KEYSEARCHER_HAVE_X86_BITSLICE
    static const CpuSearchImplementation implementation = [] {
        if (platform::cpu_supports_avx2()) {
            return CpuSearchImplementation{
                "cpu-avx2-bitslice-v1", CMD05_BITSLICE_CANDIDATES,
                cmd05_bitslice_verify_after_first_round};
        }
        return CpuSearchImplementation{
            "cpu-sse2-bitslice-v1", CMD05_SSE2_BITSLICE_CANDIDATES,
            cmd05_sse2_bitslice_verify_after_first_round};
    }();
#else
    static const CpuSearchImplementation implementation{"cpu-reference-v1"};
#endif
    return implementation;
}

const CpuSearchImplementation& selected_cpu_implementation(
    CpuImplementation selection)
{
#ifdef KEYSEARCHER_HAVE_X86_BITSLICE
    static const CpuSearchImplementation sse2{
        "cpu-sse2-bitslice-v1", CMD05_SSE2_BITSLICE_CANDIDATES,
        cmd05_sse2_bitslice_verify_after_first_round};
    static const CpuSearchImplementation avx2{
        "cpu-avx2-bitslice-v1", CMD05_BITSLICE_CANDIDATES,
        cmd05_bitslice_verify_after_first_round};
    if (selection == CpuImplementation::sse2) {
        return sse2;
    }
    if (selection == CpuImplementation::avx2 &&
        !platform::cpu_supports_avx2()) {
        throw std::runtime_error(
            "AVX2 CPU qualification requested on an unsupported processor");
    }
    if (selection == CpuImplementation::avx2) {
        return avx2;
    }
    throw std::invalid_argument("CPU qualification implementation is invalid");
#else
    static_cast<void>(selection);
    throw std::runtime_error(
        "explicit SSE2/AVX2 CPU qualification requires an x86-64 build");
#endif
}

#ifdef KEYSEARCHER_HAVE_X86_BITSLICE
void search_fibre_bitsliced(std::uint64_t group, std::uint32_t first_ordinal,
                            std::uint32_t end_ordinal,
                            const cmd05::Output& target,
                            const CpuSearchImplementation& implementation,
                            FibreSearchResult& result)
{
    std::uint8_t keys[CMD05_BITSLICE_CANDIDATES][CMD05_KEY_BYTES]{};
    const cmd05::Key representative = cmd05::key_for_ordinal(group, 0U);
    const std::uint8_t common_first_round =
        cmd05::first_round_output(representative);

    for (std::uint32_t first = first_ordinal; first < end_ordinal;
         first += implementation.batch_size) {
        const unsigned candidate_count = static_cast<unsigned>(std::min(
            end_ordinal - first,
            static_cast<std::uint32_t>(implementation.batch_size)));
        for (unsigned candidate = 0; candidate < candidate_count; ++candidate) {
            const cmd05::Key key =
                cmd05::key_for_ordinal(group, first + candidate);
            std::memcpy(keys[candidate], key.data(), key.size());
        }
        result.totals.candidates_tested += candidate_count;
        unsigned searched = 0;
        while (searched < candidate_count) {
            const int relative_match = implementation.verify(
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

FibreSearchResult search_fibre_ordinals(std::uint64_t group,
                                        std::uint32_t first_ordinal,
                                        std::uint32_t end_ordinal,
                                        const cmd05::Output& target,
                                        const CpuSearchImplementation&
                                            implementation)
{
    FibreSearchResult result;
#ifdef KEYSEARCHER_HAVE_X86_BITSLICE
    search_fibre_bitsliced(
        group, first_ordinal, end_ordinal, target, implementation, result);
#else
    static_cast<void>(implementation);
    for (std::uint32_t ordinal = first_ordinal; ordinal < end_ordinal;
         ++ordinal) {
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

FibreSearchResult search_one_fibre(std::uint64_t group,
                                   const cmd05::Output& target,
                                   const CpuSearchImplementation& implementation)
{
    return search_fibre_ordinals(
        group, 0U, cmd05::fibre_size(group), target, implementation);
}

/* Windows gives new threads normal relative priority rather than inheriting
 * the creator's thread priority. Apply the CPU policy in every compute task;
 * Linux repeats the inherited nice value harmlessly and gains the same
 * explicit ownership at the task boundary. */
FibreSearchResult search_one_fibre_at_priority(
    std::uint64_t group, const cmd05::Output& target,
    const CpuSearchImplementation& implementation, bool idle_priority)
{
    apply_cpu_search_priority(idle_priority);
    return search_one_fibre(group, target, implementation);
}

FibreSearchResult search_fibre_ordinals_at_priority(
    std::uint64_t group, std::uint32_t first_ordinal,
    std::uint32_t end_ordinal, const cmd05::Output& target,
    const CpuSearchImplementation& implementation, bool idle_priority)
{
    apply_cpu_search_priority(idle_priority);
    return search_fibre_ordinals(
        group, first_ordinal, end_ordinal, target, implementation);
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

SearchResult search_cpu_with_implementation(
    std::uint64_t first_group, std::uint64_t end_group,
    const cmd05::Output& target,
    const CandidateCallback& candidate_callback,
    const ProgressCallback& progress_callback, unsigned thread_count,
    const CpuSearchImplementation& implementation, bool idle_priority)
{
    if (end_group < first_group || end_group > cmd05::kCanonicalGroupCount) {
        throw std::out_of_range("CPU search fibre interval is invalid");
    }
    if (thread_count == 0U) {
        throw std::invalid_argument("CPU search thread count must be positive");
    }

    SearchResult result{};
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
            consume_fibre_result(search_one_fibre(
                                     batch_first, target, implementation),
                                 candidate_callback, result);
        } else {
            std::vector<std::future<FibreSearchResult>> searches;
            searches.reserve(batch_size);
            for (unsigned offset = 0; offset < batch_size; ++offset) {
                searches.push_back(std::async(
                    std::launch::async, search_one_fibre_at_priority,
                    batch_first + static_cast<std::uint64_t>(offset),
                    std::cref(target), std::cref(implementation),
                    idle_priority));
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

SearchResult search_fibre_cpu_with_implementation(
    std::uint64_t group, const cmd05::Output& target,
    const CandidateCallback& candidate_callback, unsigned thread_count,
    const CpuSearchImplementation& implementation, bool idle_priority)
{
    if (group >= cmd05::kCanonicalGroupCount) {
        throw std::out_of_range("CPU search fibre is outside the keyspace");
    }
    if (thread_count == 0U) {
        throw std::invalid_argument("CPU search thread count must be positive");
    }

    const std::uint32_t candidate_count = cmd05::fibre_size(group);
    const unsigned task_count = static_cast<unsigned>(std::min<std::uint64_t>(
        thread_count, static_cast<std::uint64_t>(candidate_count)));
    SearchResult result{};
    if (task_count == 1U) {
        consume_fibre_result(
            search_fibre_ordinals(
                group, 0U, candidate_count, target, implementation),
            candidate_callback, result);
        return result;
    }

    /* Each task owns a contiguous ordinal interval. Futures are consumed in
     * interval order so multiple colliding keys have deterministic reporting
     * even when later intervals finish first. */
    std::vector<std::future<FibreSearchResult>> searches;
    searches.reserve(task_count);
    for (unsigned task = 0U; task < task_count; ++task) {
        const auto first = static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(candidate_count) * task / task_count);
        const auto end = static_cast<std::uint32_t>(
            static_cast<std::uint64_t>(candidate_count) * (task + 1U) /
            task_count);
        searches.push_back(std::async(
            std::launch::async, search_fibre_ordinals_at_priority, group, first,
            end, std::cref(target), std::cref(implementation), idle_priority));
    }
    for (std::future<FibreSearchResult>& search : searches) {
        consume_fibre_result(search.get(), candidate_callback, result);
    }
    return result;
}

}  // namespace

SearchResult search_cpu(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        unsigned thread_count)
{
    return search_cpu_with_implementation(
        first_group, end_group, target, candidate_callback, progress_callback,
        thread_count, automatic_cpu_implementation(), false);
}

SearchResult search_fibre_cpu(std::uint64_t group,
                              const cmd05::Output& target,
                              const CandidateCallback& candidate_callback,
                              unsigned thread_count)
{
    return search_fibre_cpu_with_implementation(
        group, target, candidate_callback, thread_count,
        automatic_cpu_implementation(), false);
}

namespace {

std::uint64_t benchmark_cpu_with_implementation(
    unsigned thread_count, const CpuSearchImplementation& implementation,
    bool idle_priority)
{
    constexpr std::uint64_t kBenchmarkGroup = 0x12F684C26ULL;
#ifdef KEYSEARCHER_HAVE_X86_BITSLICE
    constexpr std::uint32_t kBenchmarkCandidates = 16384U;
#else
    /* The portable verifier is the correctness baseline for non-x86 hosts,
     * not a SIMD throughput engine. A smaller sample keeps worker admission
     * responsive while still timing hundreds of complete candidates. */
    constexpr std::uint32_t kBenchmarkCandidates = 256U;
#endif
    const cmd05::Output impossible_target = {
        0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
    };
    if (thread_count == 0U) {
        throw std::invalid_argument("CPU benchmark thread count must be positive");
    }

    const auto start = std::chrono::steady_clock::now();
    std::uint64_t candidates_tested = 0U;
    if (thread_count == 1U) {
        candidates_tested = search_fibre_ordinals(
            kBenchmarkGroup, 0U, kBenchmarkCandidates, impossible_target,
            implementation)
                                .totals.candidates_tested;
    } else {
        std::vector<std::future<FibreSearchResult>> searches;
        searches.reserve(thread_count);
        for (unsigned thread = 0U; thread < thread_count; ++thread) {
            searches.push_back(std::async(
                std::launch::async, search_fibre_ordinals_at_priority,
                kBenchmarkGroup, 0U, kBenchmarkCandidates,
                std::cref(impossible_target), std::cref(implementation),
                idle_priority));
        }
        for (std::future<FibreSearchResult>& search : searches) {
            candidates_tested += search.get().totals.candidates_tested;
        }
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    if (nanoseconds <= 0) {
        throw std::runtime_error("CPU benchmark clock did not advance");
    }
    const std::uint64_t rate =
        candidates_tested * 1000000000ULL /
        static_cast<std::uint64_t>(nanoseconds);
    return rate == 0U ? 1U : rate;
}

}  // namespace

std::uint64_t benchmark_cpu(unsigned thread_count)
{
    return benchmark_cpu_with_implementation(
        thread_count, automatic_cpu_implementation(), false);
}

namespace {

/* Keep the campaign executor and its control-plane work at normal priority.
 * One coordinating compute task owns CPU scheduling for the complete backend
 * call and synchronously propagates callbacks and exceptions to the caller. */
SearchResult run_cpu_backend_search(
    std::uint64_t first_group, std::uint64_t end_group,
    const cmd05::Output& target,
    const CandidateCallback& candidate_callback,
    const ProgressCallback& progress_callback, unsigned thread_count,
    const CpuSearchImplementation& implementation, bool idle_priority)
{
    apply_cpu_search_priority(idle_priority);
    if (end_group > first_group && end_group - first_group == 1U) {
        SearchResult result = search_fibre_cpu_with_implementation(
            first_group, target, candidate_callback, thread_count,
            implementation, idle_priority);
        if (progress_callback) {
            progress_callback(1U);
        }
        return result;
    }
    return search_cpu_with_implementation(
        first_group, end_group, target, candidate_callback, progress_callback,
        thread_count, implementation, idle_priority);
}

std::uint64_t run_cpu_backend_benchmark(
    unsigned thread_count, const CpuSearchImplementation& implementation,
    bool idle_priority)
{
    apply_cpu_search_priority(idle_priority);
    return benchmark_cpu_with_implementation(
        thread_count, implementation, idle_priority);
}

class CpuBackend final : public SearchBackend {
public:
    CpuBackend(unsigned thread_count,
               const CpuSearchImplementation& implementation,
               bool idle_priority)
        : thread_count_(thread_count), implementation_(implementation),
          idle_priority_(idle_priority),
          backend_version_(implementation.version),
          configuration_fingerprint_(
              backend_version_ + ".threads-" + std::to_string(thread_count))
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
        return backend_version_;
    }

    std::string_view configuration_fingerprint() const noexcept override
    {
        return configuration_fingerprint_;
    }

    std::uint64_t benchmark() const override
    {
        return std::async(
                   std::launch::async, run_cpu_backend_benchmark, thread_count_,
                   std::cref(implementation_), idle_priority_)
            .get();
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback&) const override
    {
        return std::async(
                   std::launch::async, run_cpu_backend_search, first_group,
                   end_group, std::cref(target), std::cref(candidate_callback),
                   std::cref(progress_callback), thread_count_,
                   std::cref(implementation_), idle_priority_)
            .get();
    }

private:
    unsigned thread_count_;
    const CpuSearchImplementation& implementation_;
    bool idle_priority_;
    std::string backend_version_;
    std::string configuration_fingerprint_;
};

}  // namespace

std::unique_ptr<SearchBackend> make_cpu_backend(unsigned thread_count,
                                                bool idle_priority)
{
    return std::make_unique<CpuBackend>(
        thread_count, automatic_cpu_implementation(), idle_priority);
}

std::unique_ptr<SearchBackend> make_cpu_backend_for_qualification(
    unsigned thread_count, CpuImplementation implementation,
    bool idle_priority)
{
    return std::make_unique<CpuBackend>(
        thread_count, selected_cpu_implementation(implementation),
        idle_priority);
}

}  // namespace keysearcher
