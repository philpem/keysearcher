/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Bounded HIP configuration fingerprint construction. The fingerprint is a
 * diagnostic identity, not a security primitive: a versioned 64-bit FNV-1a
 * digest keeps the ABI value fixed-size while covering unbounded vendor and
 * build strings. Length-prefixing prevents adjacent fields from becoming
 * ambiguous when their contents change.
 */
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace keysearcher::hip_provider {

class FingerprintDigest {
public:
    void append_integer(std::uint64_t value)
    {
        for (unsigned shift = 0U; shift < 64U; shift += 8U) {
            append_byte(static_cast<std::uint8_t>(value >> shift));
        }
    }

    void append_string(std::string_view value)
    {
        append_integer(value.size());
        for (const char character : value) {
            append_byte(static_cast<std::uint8_t>(character));
        }
    }

    std::uint64_t value() const noexcept { return digest_; }

private:
    void append_byte(std::uint8_t value)
    {
        constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
        digest_ ^= value;
        digest_ *= kFnvPrime;
    }

    std::uint64_t digest_ = UINT64_C(14695981039346656037);
};

inline std::string configuration_fingerprint(
    std::string_view provider_version, std::string_view build,
    std::uint32_t runtime_version, std::string_view architecture,
    std::uint32_t workgroup_size)
{
    FingerprintDigest builder;
    builder.append_string(provider_version);
    builder.append_string(build);
    builder.append_integer(runtime_version);
    builder.append_string(architecture);
    builder.append_integer(workgroup_size);
    const std::uint64_t digest = builder.value();

    static constexpr char kHex[] = "0123456789abcdef";
    std::array<char, 22U> output{};
    output[0] = 'h';
    output[1] = 'i';
    output[2] = 'p';
    output[3] = '1';
    output[4] = '-';
    for (std::size_t index = 0U; index < 16U; ++index) {
        const unsigned shift = static_cast<unsigned>((15U - index) * 4U);
        output[5U + index] = kHex[(digest >> shift) & 0x0FU];
    }
    return output.data();
}

}  // namespace keysearcher::hip_provider
