/* SPDX-License-Identifier: GPL-3.0-or-later */
#include <keysearcher/cpu_search.hpp>

#include "cpu_cmd05_bitslice.h"

#include <cstdlib>
#include <iostream>
#include <memory>

namespace {

void ignore_candidate(const keysearcher::cmd05::Key&)
{
}

}  // namespace

int main()
{
    const std::unique_ptr<keysearcher::SearchBackend> backend =
        keysearcher::make_cpu_backend();
    if (backend->kind() != "cpu") {
        std::cerr << "CPU backend exposes the wrong protocol kind\n";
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

    constexpr std::uint64_t known_group = 0x12F684C26ULL;
    const keysearcher::cmd05::Key known_key = {
        0x23U, 0x24U, 0x25U, 0x26U, 0x27U, 0x28U, 0x29U,
    };
    const keysearcher::cmd05::Output target = {
        0xD7U, 0x9FU, 0x84U, 0x4AU, 0x03U, 0x69U, 0xD0U, 0x48U,
    };
    const std::uint32_t known_ordinal =
        keysearcher::cmd05::ordinal_for_key(known_key);
    const std::uint32_t batch_start = known_ordinal - known_ordinal % 256U;
    std::uint8_t keys[CMD05_BITSLICE_CANDIDATES][CMD05_KEY_BYTES]{};
    unsigned batch_count = 0;
    for (; batch_count < CMD05_BITSLICE_CANDIDATES; ++batch_count) {
        const std::uint32_t ordinal = batch_start + batch_count;
        if (ordinal >= keysearcher::cmd05::fibre_size(known_group)) {
            break;
        }
        const keysearcher::cmd05::Key key =
            keysearcher::cmd05::key_for_ordinal(known_group, ordinal);
        for (std::size_t byte = 0; byte < key.size(); ++byte) {
            keys[batch_count][byte] = key[byte];
        }
    }
    const keysearcher::cmd05::Key representative =
        keysearcher::cmd05::key_for_ordinal(known_group, batch_start);
    const std::uint8_t first_round =
        keysearcher::cmd05::first_round_output(representative);
    const int match = cmd05_bitslice_verify_after_first_round(
        keys, batch_count, first_round, target.data());
    const int expected_match = static_cast<int>(known_ordinal - batch_start);
    if (match != expected_match) {
        std::cerr << "runtime-target AVX2 search did not recover the known key\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
