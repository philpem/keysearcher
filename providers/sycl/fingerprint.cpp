/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Minimal SHA-256 implementation used only for deterministic provider
 * fingerprints. Keeping it local avoids adding a crypto-library dependency to
 * an optional provider whose package already has a substantial runtime closure.
 */
#include "fingerprint.hpp"

#include "build_identity.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace keysearcher::sycl_provider {
namespace {

constexpr std::array<std::uint32_t, 64> kRoundConstants = {
    0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U,
    0x3956C25BU, 0x59F111F1U, 0x923F82A4U, 0xAB1C5ED5U,
    0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U,
    0x72BE5D74U, 0x80DEB1FEU, 0x9BDC06A7U, 0xC19BF174U,
    0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU,
    0x2DE92C6FU, 0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU,
    0x983E5152U, 0xA831C66DU, 0xB00327C8U, 0xBF597FC7U,
    0xC6E00BF3U, 0xD5A79147U, 0x06CA6351U, 0x14292967U,
    0x27B70A85U, 0x2E1B2138U, 0x4D2C6DFCU, 0x53380D13U,
    0x650A7354U, 0x766A0ABBU, 0x81C2C92EU, 0x92722C85U,
    0xA2BFE8A1U, 0xA81A664BU, 0xC24B8B70U, 0xC76C51A3U,
    0xD192E819U, 0xD6990624U, 0xF40E3585U, 0x106AA070U,
    0x19A4C116U, 0x1E376C08U, 0x2748774CU, 0x34B0BCB5U,
    0x391C0CB3U, 0x4ED8AA4AU, 0x5B9CCA4FU, 0x682E6FF3U,
    0x748F82EEU, 0x78A5636FU, 0x84C87814U, 0x8CC70208U,
    0x90BEFFFAU, 0xA4506CEBU, 0xBEF9A3F7U, 0xC67178F2U,
};

std::uint32_t rotate_right(std::uint32_t value, unsigned count)
{
    return (value >> count) | (value << (32U - count));
}

void process_block(const std::uint8_t* block,
                   std::array<std::uint32_t, 8>* state)
{
    std::array<std::uint32_t, 64> words{};
    for (std::size_t index = 0; index < 16U; ++index) {
        const std::size_t offset = index * 4U;
        words[index] = (static_cast<std::uint32_t>(block[offset]) << 24U) |
                       (static_cast<std::uint32_t>(block[offset + 1U]) << 16U) |
                       (static_cast<std::uint32_t>(block[offset + 2U]) << 8U) |
                       static_cast<std::uint32_t>(block[offset + 3U]);
    }
    for (std::size_t index = 16U; index < words.size(); ++index) {
        const std::uint32_t previous15 = words[index - 15U];
        const std::uint32_t previous2 = words[index - 2U];
        const std::uint32_t sigma0 = rotate_right(previous15, 7U) ^
                                     rotate_right(previous15, 18U) ^
                                     (previous15 >> 3U);
        const std::uint32_t sigma1 = rotate_right(previous2, 17U) ^
                                     rotate_right(previous2, 19U) ^
                                     (previous2 >> 10U);
        words[index] = words[index - 16U] + sigma0 + words[index - 7U] + sigma1;
    }

    std::uint32_t a = (*state)[0];
    std::uint32_t b = (*state)[1];
    std::uint32_t c = (*state)[2];
    std::uint32_t d = (*state)[3];
    std::uint32_t e = (*state)[4];
    std::uint32_t f = (*state)[5];
    std::uint32_t g = (*state)[6];
    std::uint32_t h = (*state)[7];
    for (std::size_t index = 0; index < words.size(); ++index) {
        const std::uint32_t upper_sigma1 = rotate_right(e, 6U) ^
                                           rotate_right(e, 11U) ^
                                           rotate_right(e, 25U);
        const std::uint32_t choice = (e & f) ^ (~e & g);
        const std::uint32_t temporary1 = h + upper_sigma1 + choice +
                                         kRoundConstants[index] + words[index];
        const std::uint32_t upper_sigma0 = rotate_right(a, 2U) ^
                                           rotate_right(a, 13U) ^
                                           rotate_right(a, 22U);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temporary2 = upper_sigma0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temporary1;
        d = c;
        c = b;
        b = a;
        a = temporary1 + temporary2;
    }
    (*state)[0] += a;
    (*state)[1] += b;
    (*state)[2] += c;
    (*state)[3] += d;
    (*state)[4] += e;
    (*state)[5] += f;
    (*state)[6] += g;
    (*state)[7] += h;
}

std::string base64url(const std::array<std::uint8_t, 32>& bytes)
{
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string output;
    output.reserve(43U);
    std::uint32_t accumulator = 0U;
    unsigned bit_count = 0U;
    for (const std::uint8_t byte : bytes) {
        accumulator = (accumulator << 8U) | byte;
        bit_count += 8U;
        while (bit_count >= 6U) {
            bit_count -= 6U;
            output.push_back(kAlphabet[(accumulator >> bit_count) & 0x3FU]);
        }
    }
    if (bit_count != 0U) {
        output.push_back(kAlphabet[(accumulator << (6U - bit_count)) & 0x3FU]);
    }
    return output;
}

void append_field(std::string* destination, std::string_view value)
{
    destination->append(std::to_string(value.size()));
    destination->push_back(':');
    destination->append(value);
}

}  // namespace

NonUniqueDeviceClass non_unique_device_class(
    const LocalDeviceIdentity& identity) noexcept
{
    return NonUniqueDeviceClass{identity.vendor_id, identity.device_id};
}

std::array<std::uint8_t, 32> sha256(std::string_view input)
{
    std::array<std::uint32_t, 8> state = {
        0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
        0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
    };

    std::size_t offset = 0U;
    while (input.size() - offset >= 64U) {
        process_block(reinterpret_cast<const std::uint8_t*>(input.data() + offset),
                      &state);
        offset += 64U;
    }

    std::array<std::uint8_t, 128> tail{};
    const std::size_t remainder = input.size() - offset;
    for (std::size_t index = 0U; index < remainder; ++index) {
        tail[index] = static_cast<std::uint8_t>(input[offset + index]);
    }
    tail[remainder] = 0x80U;
    const std::size_t padded_size = remainder < 56U ? 64U : 128U;
    const std::uint64_t bit_length =
        static_cast<std::uint64_t>(input.size()) * 8U;
    for (unsigned index = 0U; index < 8U; ++index) {
        tail[padded_size - 1U - index] =
            static_cast<std::uint8_t>(bit_length >> (index * 8U));
    }
    process_block(tail.data(), &state);
    if (padded_size == 128U) {
        process_block(tail.data() + 64U, &state);
    }

    std::array<std::uint8_t, 32> digest{};
    for (std::size_t word = 0U; word < state.size(); ++word) {
        for (unsigned byte = 0U; byte < 4U; ++byte) {
            digest[word * 4U + byte] = static_cast<std::uint8_t>(
                state[word] >> (24U - byte * 8U));
        }
    }
    return digest;
}

std::string configuration_fingerprint(std::string_view driver_version,
                                      NonUniqueDeviceClass device_class,
                                      std::uint32_t work_group_size,
                                      std::string_view kernel_variant)
{
    std::string material;
    append_field(&material, "sycl-bitslice-v1");
    append_field(&material, provider_build_id());
    append_field(&material, driver_version);
    append_field(&material, std::to_string(device_class.vendor_id));
    append_field(&material, std::to_string(device_class.device_id));
    append_field(&material, std::to_string(work_group_size));
    append_field(&material, kernel_variant);
    return "sycl1-" + base64url(sha256(material));
}

}  // namespace keysearcher::sycl_provider
