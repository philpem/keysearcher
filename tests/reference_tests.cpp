/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Fixed-vector and boundary tests for the portable CMD05 reference contract.
 * Diagnostics report the property and expected/actual binary values without a
 * third-party test framework so the reference target remains easy to embed.
 */
#include <keysearcher/cmd05.hpp>

#include <array>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>

namespace {

using keysearcher::cmd05::Key;
using keysearcher::cmd05::Output;

template <std::size_t Size>
std::string hexadecimal(const std::array<std::uint8_t, Size>& bytes)
{
    std::ostringstream stream;
    stream << std::hex << std::uppercase << std::setfill('0');
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        if (index != 0) {
            stream << ' ';
        }
        stream << std::setw(2) << static_cast<unsigned>(bytes[index]);
    }
    return stream.str();
}
bool expect_output(const Key& key, const Output& expected)
{
    const Output actual = keysearcher::cmd05::transform(key);
    if (actual == expected) {
        return true;
    }
    std::cerr << "CMD05 transform mismatch: expected " << hexadecimal(expected)
              << ", actual " << hexadecimal(actual) << '\n';
    return false;
}

bool test_known_vector()
{
    const std::array<std::pair<Key, Output>, 4> vectors = {{
        {{0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29},
         {0xD7, 0x9F, 0x84, 0x4A, 0x03, 0x69, 0xD0, 0x48}},
        {{0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
         {0xEE, 0xF6, 0xB0, 0x57, 0xF9, 0x2C, 0x76, 0x92}},
        {{0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF},
         {0xFA, 0x6F, 0x90, 0x25, 0x58, 0x0D, 0x4D, 0x72}},
        {{0x00, 0x7F, 0xFF, 0x80, 0x01, 0x81, 0xFF},
         {0x89, 0xEA, 0x29, 0x0F, 0x14, 0x2E, 0x29, 0xB0}},
    }};
    for (const auto& [key, expected] : vectors) {
        if (!expect_output(key, expected)) {
            return false;
        }
    }

    const Key key = vectors.front().first;
    const Output expected = vectors.front().second;
    if (!keysearcher::cmd05::verifies(key, expected)) {
        std::cerr << "known CMD05 key did not verify against its target\n";
        return false;
    }
    return true;
}

bool test_fibre_round_trip()
{
    const std::array<Key, 4> keys = {{
        {0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x29},
        {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00},
        {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF},
        {0x00, 0x7F, 0xFF, 0x80, 0x01, 0x81, 0xFF},
    }};

    for (const Key& key : keys) {
        const std::uint64_t group = keysearcher::cmd05::encode_fibre_group(key);
        const std::uint32_t ordinal = keysearcher::cmd05::ordinal_for_key(key);
        const Key recovered = keysearcher::cmd05::key_for_ordinal(group, ordinal);
        if (recovered != key) {
            std::cerr << "fibre round trip mismatch for key " << hexadecimal(key)
                      << ", recovered " << hexadecimal(recovered) << '\n';
            return false;
        }
    }

    const Key regression_key = {0x23, 0x24, 0x25, 0x26,
                                0x27, 0x28, 0x29};
    if (keysearcher::cmd05::encode_fibre_group(regression_key) !=
        0x12F684C26ULL) {
        std::cerr << "known key mapped to the wrong canonical fibre group\n";
        return false;
    }
    if (keysearcher::cmd05::ordinal_for_key(regression_key) != 222180U) {
        std::cerr << "known key mapped to the wrong fibre ordinal\n";
        return false;
    }
    return true;
}

bool test_fibre_boundaries()
{
    if (keysearcher::cmd05::fibre_size(0) != 1U) {
        std::cerr << "lowest canonical fibre should contain one key\n";
        return false;
    }
    const Key central_key = {0x00, 0x00, 0x00, 0x00,
                             0xFF, 0xFF, 0xFF};
    if (keysearcher::cmd05::fibre_size(
            keysearcher::cmd05::encode_fibre_group(central_key)) != 16777216U) {
        std::cerr << "central canonical fibre should contain 256^3 keys\n";
        return false;
    }

    try {
        static_cast<void>(keysearcher::cmd05::decode_fibre_group(
            keysearcher::cmd05::kCanonicalGroupCount));
        std::cerr << "out-of-range canonical fibre group was accepted\n";
        return false;
    } catch (const std::out_of_range&) {
    }
    return true;
}

}  // namespace

int main()
{
    if (!test_known_vector() || !test_fibre_round_trip() ||
        !test_fibre_boundaries()) {
        return 1;
    }
    std::cout << "keysearcher reference tests passed\n";
    return 0;
}
