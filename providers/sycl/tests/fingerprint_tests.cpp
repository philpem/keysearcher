/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Known SHA-256 vectors and provider fingerprint stability checks. These tests
 * keep server-visible configuration identity independent of vendor hardware.
 */
#include "fingerprint.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <string>

namespace {

std::string hexadecimal(const std::array<std::uint8_t, 32>& digest)
{
    static constexpr char kHex[] = "0123456789abcdef";
    std::string result;
    result.reserve(64U);
    for (const std::uint8_t byte : digest) {
        result.push_back(kHex[byte >> 4U]);
        result.push_back(kHex[byte & 0x0FU]);
    }
    return result;
}

bool expect_digest(std::string_view input, std::string_view expected)
{
    const std::string actual = hexadecimal(
        keysearcher::sycl_provider::sha256(input));
    if (actual != expected) {
        std::cerr << "SHA-256 mismatch for input length " << input.size()
                  << ": expected " << expected << ", actual " << actual
                  << '\n';
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    if (!expect_digest(
            "",
            "e3b0c44298fc1c149afbf4c8996fb924"
            "27ae41e4649b934ca495991b7852b855") ||
        !expect_digest(
            "abc",
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad")) {
        return 1;
    }

    keysearcher::sycl_provider::LocalDeviceIdentity first_identity{};
    first_identity.uuid.front() = 0x11U;
    first_identity.vendor_id = 0x8086U;
    first_identity.device_id = 0x56A6U;
    keysearcher::sycl_provider::LocalDeviceIdentity second_identity =
        first_identity;
    second_identity.uuid.front() = 0x22U;

    const std::string first =
        keysearcher::sycl_provider::configuration_fingerprint(
            "1.2.3",
            keysearcher::sycl_provider::non_unique_device_class(first_identity),
            128U);
    const std::string repeated =
        keysearcher::sycl_provider::configuration_fingerprint(
            "1.2.3",
            keysearcher::sycl_provider::non_unique_device_class(second_identity),
            128U);
    const std::string changed_driver =
        keysearcher::sycl_provider::configuration_fingerprint(
            "1.2.4",
            keysearcher::sycl_provider::non_unique_device_class(first_identity),
            128U);
    keysearcher::sycl_provider::LocalDeviceIdentity different_class =
        first_identity;
    ++different_class.device_id;
    const std::string changed_device_class =
        keysearcher::sycl_provider::configuration_fingerprint(
            "1.2.3",
            keysearcher::sycl_provider::non_unique_device_class(different_class),
            128U);
    const std::string changed_work_group =
        keysearcher::sycl_provider::configuration_fingerprint(
            "1.2.3",
            keysearcher::sycl_provider::non_unique_device_class(first_identity),
            256U);
    if (first != repeated) {
        std::cerr << "local device UUID changed the server-visible fingerprint\n";
        return 1;
    }
    if (first == changed_driver || first == changed_device_class ||
        first == changed_work_group || first.size() >= 64U ||
        first.rfind("sycl1-", 0U) != 0U) {
        std::cerr << "SYCL configuration fingerprint contract failed\n";
        return 1;
    }
    return 0;
}
