/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host differential test for Metal's GPU-side CMD05 round-23 preparation
 * helper against the authoritative portable reference implementation.
 */
#include "metal/first_round.hpp"

#include <keysearcher/cmd05.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

bool check_key(const keysearcher::cmd05::Key& key)
{
    const std::uint8_t expected = keysearcher::cmd05::first_round_output(key);
    const std::uint8_t actual =
        keysearcher::metal_backend::scalar_first_round_output(key.data());
    if (actual != expected) {
        std::cerr << "Metal scalar_first_round_output mismatch: expected 0x"
                  << std::hex << std::setw(2) << std::setfill('0')
                  << static_cast<unsigned>(expected) << ", actual 0x"
                  << std::setw(2) << static_cast<unsigned>(actual) << '\n';
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    constexpr std::array<keysearcher::cmd05::Key, 8> kBoundaryKeys{{
        {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
        {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF},
        {0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80},
        {0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF},
        {0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00},
        {0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD},
        {0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54, 0x32},
        {0xFF, 0xFF, 0xFF, 0x80, 0x00, 0x00, 0x01},
    }};
    for (const auto& key : kBoundaryKeys) {
        if (!check_key(key)) {
            return EXIT_FAILURE;
        }
    }

    /* Check deterministic pseudo-random keys across the full 56-bit space. */
    std::uint64_t state = UINT64_C(0x9E3779B97F4A7C15);
    for (unsigned iteration = 0U; iteration < 128U; ++iteration) {
        state = state * UINT64_C(6364136223846793005) +
                UINT64_C(1442695040888963407);
        keysearcher::cmd05::Key key{};
        for (std::size_t byte = 0U; byte < key.size(); ++byte) {
            key[byte] = static_cast<std::uint8_t>((state >> (byte * 8U)) & 0xFFU);
        }
        if (!check_key(key)) {
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}
