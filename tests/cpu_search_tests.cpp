/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CPU search contract and optional x86 runtime-dispatch regression tests.
 * Every platform covers portable search, ordinal partitioning and ordered
 * collection. x86 builds additionally force AVX2 and baseline SSE2 over the
 * same known candidate.
 */
#include <keysearcher/backend_self_test.hpp>
#include <keysearcher/cpu_search.hpp>

#ifdef KEYSEARCHER_TEST_X86_BITSLICE
#include "cpu_cmd05_bitslice.h"
#endif
#include "platform.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void ignore_candidate(const keysearcher::cmd05::Key&)
{
}

std::vector<keysearcher::cmd05::Key> recorded_candidates;
std::uint64_t recorded_groups = 0;

#ifdef KEYSEARCHER_TEST_X86_BITSLICE
constexpr std::uint64_t kKnownGroup = 0x12F684C26ULL;
constexpr keysearcher::cmd05::Key kKnownKey = {
    0x23U, 0x24U, 0x25U, 0x26U, 0x27U, 0x28U, 0x29U,
};
constexpr keysearcher::cmd05::Output kKnownTarget = {
    0xD7U, 0x9FU, 0x84U, 0x4AU, 0x03U, 0x69U, 0xD0U, 0x48U,
};
constexpr keysearcher::cmd05::Key kThreadedKey = {
    0x01U, 0x01U, 0x01U, 0x00U, 0x00U, 0x00U, 0x00U,
};
#endif

void record_candidate(const keysearcher::cmd05::Key& key)
{
    recorded_candidates.push_back(key);
}

void record_progress(std::uint64_t groups)
{
    recorded_groups = groups;
}

#ifdef KEYSEARCHER_TEST_X86_BITSLICE
using BitsliceVerify = int (*)(const std::uint8_t (*)[CMD05_KEY_BYTES],
                               unsigned, std::uint8_t, const std::uint8_t*);

bool test_parallel_fibre_recovery()
{
    recorded_candidates.clear();
    const keysearcher::SearchResult result = keysearcher::search_fibre_cpu(
        kKnownGroup, kKnownTarget, record_candidate, 2U);
    if (result.candidates_tested != keysearcher::cmd05::fibre_size(kKnownGroup) ||
        result.candidates_found != 1U || recorded_candidates.size() != 1U ||
        recorded_candidates.front() != kKnownKey) {
        std::cerr << "parallel fibre recovery did not return the known key\n";
        return false;
    }
    return true;
}

bool test_bitslice_known_candidate(BitsliceVerify verify,
                                   unsigned batch_capacity,
                                   std::string_view implementation)
{
    const std::uint32_t known_ordinal =
        keysearcher::cmd05::ordinal_for_key(kKnownKey);
    const std::uint32_t batch_start =
        known_ordinal - known_ordinal % batch_capacity;
    std::uint8_t keys[CMD05_BITSLICE_CANDIDATES][CMD05_KEY_BYTES]{};
    unsigned batch_count = 0U;
    for (; batch_count < batch_capacity; ++batch_count) {
        const std::uint32_t ordinal = batch_start + batch_count;
        if (ordinal >= keysearcher::cmd05::fibre_size(kKnownGroup)) {
            break;
        }
        const keysearcher::cmd05::Key key =
            keysearcher::cmd05::key_for_ordinal(kKnownGroup, ordinal);
        for (std::size_t byte = 0U; byte < key.size(); ++byte) {
            keys[batch_count][byte] = key[byte];
        }
    }
    const keysearcher::cmd05::Key representative =
        keysearcher::cmd05::key_for_ordinal(kKnownGroup, batch_start);
    const int match = verify(
        keys, batch_count,
        keysearcher::cmd05::first_round_output(representative),
        kKnownTarget.data());
    const int expected_match = static_cast<int>(known_ordinal - batch_start);
    if (match != expected_match) {
        std::cerr << implementation
                  << " runtime-target search did not recover the known key\n";
        return false;
    }
    return true;
}

bool test_sse2_matches_avx2_outputs()
{
    if (!keysearcher::platform::cpu_supports_avx2()) {
        return true;
    }

    constexpr unsigned candidate_count = CMD05_SSE2_BITSLICE_CANDIDATES;
    std::uint8_t keys[candidate_count][CMD05_KEY_BYTES]{};
    std::uint8_t sse2_outputs[candidate_count][8]{};
    std::uint8_t avx2_outputs[candidate_count][8]{};
    for (unsigned candidate = 0U; candidate < candidate_count; ++candidate) {
        const keysearcher::cmd05::Key key =
            keysearcher::cmd05::key_for_ordinal(kKnownGroup, candidate);
        std::copy(key.begin(), key.end(), keys[candidate]);
    }
    const std::uint8_t first_round = keysearcher::cmd05::first_round_output(
        keysearcher::cmd05::key_for_ordinal(kKnownGroup, 0U));
    if (cmd05_sse2_bitslice_decrypt_after_first_round(
            keys, candidate_count, first_round, sse2_outputs) != 0 ||
        cmd05_bitslice_decrypt_after_first_round(
            keys, candidate_count, first_round, avx2_outputs) != 0) {
        std::cerr << "SIMD output-equivalence setup failed\n";
        return false;
    }
    for (unsigned candidate = 0U; candidate < candidate_count; ++candidate) {
        if (!std::equal(sse2_outputs[candidate],
                        sse2_outputs[candidate] + 8U,
                        avx2_outputs[candidate])) {
            std::cerr << "SSE2 and AVX2 outputs differ at candidate "
                      << candidate << '\n';
            return false;
        }
    }
    return true;
}

bool test_explicit_backend(keysearcher::CpuImplementation implementation,
                           unsigned thread_count,
                           std::string_view expected_version)
{
    const std::uint64_t group =
        keysearcher::cmd05::encode_fibre_group(kThreadedKey);
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(kThreadedKey);
    const std::unique_ptr<keysearcher::SearchBackend> backend =
        keysearcher::make_cpu_backend_for_qualification(
            thread_count, implementation);
    const std::string expected_fingerprint =
        std::string(expected_version) + ".threads-" +
        std::to_string(thread_count);
    recorded_candidates.clear();
    recorded_groups = 0U;
    const keysearcher::SearchResult result = backend->search(
        group, group + 1U, target, record_candidate, record_progress);
    if (backend->backend_version() != expected_version ||
        backend->configuration_fingerprint() != expected_fingerprint ||
        result.candidates_tested != keysearcher::cmd05::fibre_size(group) ||
        result.candidates_found != 1U || recorded_candidates.size() != 1U ||
        recorded_candidates.front() != kThreadedKey || recorded_groups != 1U) {
        std::cerr << "explicit " << expected_version
                  << " qualification backend with " << thread_count
                  << " threads did not complete one fibre correctly\n";
        return false;
    }
    return true;
}

bool test_explicit_qualification_implementations()
{
    if (!test_explicit_backend(keysearcher::CpuImplementation::sse2, 1U,
                               "cpu-sse2-bitslice-v1") ||
        !test_explicit_backend(keysearcher::CpuImplementation::sse2, 4U,
                               "cpu-sse2-bitslice-v1")) {
        return false;
    }

    if (!keysearcher::platform::cpu_supports_avx2()) {
        try {
            static_cast<void>(keysearcher::make_cpu_backend_for_qualification(
                1U, keysearcher::CpuImplementation::avx2));
        } catch (const std::runtime_error&) {
            return true;
        }
        std::cerr << "explicit AVX2 qualification accepted unsupported hardware\n";
        return false;
    }

    return test_explicit_backend(keysearcher::CpuImplementation::avx2, 1U,
                                 "cpu-avx2-bitslice-v1") &&
           test_explicit_backend(keysearcher::CpuImplementation::avx2, 4U,
                                 "cpu-avx2-bitslice-v1");
}
#endif

}  // namespace

int main()
{
    const std::unique_ptr<keysearcher::SearchBackend> backend =
        keysearcher::make_cpu_backend();
    if (backend->backend_version().empty() ||
        backend->configuration_fingerprint().empty()) {
        std::cerr << "CPU backend does not expose configuration identity\n";
        return EXIT_FAILURE;
    }
    if (backend->kind() != "cpu") {
        std::cerr << "CPU backend exposes the wrong protocol kind\n";
        return EXIT_FAILURE;
    }
    try {
        const keysearcher::BackendSelfTestReport smoke =
            keysearcher::run_backend_self_test(*backend);
        if (smoke.positive.candidates_found != 1U ||
            smoke.negative.candidates_found != 0U) {
            std::cerr << "CPU positive/negative smoke returned invalid counts\n";
            return EXIT_FAILURE;
        }
    } catch (const std::exception& error) {
        std::cerr << "CPU positive/negative smoke failed: " << error.what()
                  << '\n';
        return EXIT_FAILURE;
    }
    const keysearcher::cmd05::Key zero_key{};
    const keysearcher::cmd05::Output zero_target =
        keysearcher::cmd05::transform(zero_key);
    const keysearcher::SearchResult small_search = keysearcher::search_cpu(
        0U, 1U, zero_target, ignore_candidate);
    if (small_search.candidates_tested != 1U ||
        small_search.candidates_found != 1U) {
        std::cerr << "CPU search did not exhaust the one-candidate fibre\n";
        return EXIT_FAILURE;
    }
    const keysearcher::SearchResult backend_search = backend->search(
        0U, 1U, zero_target, ignore_candidate);
    if (backend_search.candidates_tested != small_search.candidates_tested ||
        backend_search.candidates_found != small_search.candidates_found) {
        std::cerr << "CPU backend contract disagrees with the CPU search API\n";
        return EXIT_FAILURE;
    }

    /* Parallel workers may finish out of order internally, but externally the
     * backend must report candidates and checkpoint only a contiguous batch of
     * complete fibres. The first three canonical fibres each contain one key. */
    const std::unique_ptr<keysearcher::SearchBackend> parallel_backend =
        keysearcher::make_cpu_backend(3U);
    recorded_candidates.clear();
    recorded_groups = 0;
    const keysearcher::SearchResult parallel_search = parallel_backend->search(
        0U, 3U, zero_target, record_candidate, record_progress);
    if (parallel_search.candidates_tested != 3U ||
        parallel_search.candidates_found != 1U ||
        recorded_candidates.size() != 1U ||
        recorded_candidates.front() != zero_key || recorded_groups != 3U) {
        std::cerr << "parallel CPU search did not publish a complete ordered batch\n";
        return EXIT_FAILURE;
    }

    bool rejected_zero_threads = false;
    try {
        keysearcher::search_cpu(0U, 1U, zero_target, ignore_candidate, {}, 0U);
    } catch (const std::invalid_argument&) {
        rejected_zero_threads = true;
    }
    if (!rejected_zero_threads) {
        std::cerr << "CPU search accepted a zero thread count\n";
        return EXIT_FAILURE;
    }

#ifdef KEYSEARCHER_TEST_X86_BITSLICE
    const bool avx2_passed = !keysearcher::platform::cpu_supports_avx2() ||
                             test_bitslice_known_candidate(
                                 cmd05_bitslice_verify_after_first_round,
                                 CMD05_BITSLICE_CANDIDATES, "AVX2");
    if (!avx2_passed || !test_explicit_qualification_implementations() ||
        !test_bitslice_known_candidate(
            cmd05_sse2_bitslice_verify_after_first_round,
            CMD05_SSE2_BITSLICE_CANDIDATES, "SSE2") ||
        !test_sse2_matches_avx2_outputs() || !test_parallel_fibre_recovery()) {
        return EXIT_FAILURE;
    }
#endif
#ifdef KEYSEARCHER_TEST_X86_BITSLICE
    /* The production benchmark's fixed fibre is intentionally large enough
     * for SIMD timing stability. Running it through the scalar reference path
     * would make portable CI impractically slow; portable search correctness
     * is covered by the bounded one- and three-fibre checks above. */
    const std::uint64_t benchmark_rate = keysearcher::benchmark_cpu(2U);
    if (benchmark_rate == 0U) {
        std::cerr << "bounded CPU benchmark returned a zero rate\n";
        return EXIT_FAILURE;
    }
    std::cout << "two-thread CPU benchmark: " << benchmark_rate
              << " candidates/s\n";
#endif
    return EXIT_SUCCESS;
}
