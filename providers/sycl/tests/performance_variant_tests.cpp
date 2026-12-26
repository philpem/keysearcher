/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Verify the stable metadata consumed by the optional performance ABI. These
 * checks do not require Intel hardware; device-side correctness is exercised
 * by the worker's normal qualification sequence for each constructed variant.
 */
#include "engine.hpp"

#include <array>
#include <iostream>
#include <string_view>

int main()
{
    using keysearcher::sycl_provider::PerformanceVariant;
    const auto& variants =
        keysearcher::sycl_provider::performance_variants();
    constexpr std::array<std::string_view, 6> kExpectedIds{{
        "slm-native59-round7-wg64-auto-grf",
        "private-native59-round7-wg64-auto-grf",
        "slm-key-data-native59-compact-round7-wg64",
        "esimd-bfn59-slm-key-data-round7-256grf",
        "slm-plane-major-wg64-auto-grf",
        "slm-native59-round7-wg64",
    }};
    constexpr std::array<std::uint32_t, 6> kExpectedWorkGroupSizes{{
        64U, 64U, 64U, 64U, 64U, 64U,
    }};

    unsigned production_count = 0U;
    for (std::size_t index = 0U; index < variants.size(); ++index) {
        const PerformanceVariant& variant = variants[index];
        if (variant.id != kExpectedIds[index] ||
            variant.work_group_size != kExpectedWorkGroupSizes[index] ||
            variant.display_name.empty() ||
            keysearcher::sycl_provider::find_performance_variant(variant.id) !=
                &variant) {
            std::cerr << "invalid SYCL performance variant at index " << index
                      << '\n';
            return 1;
        }
        production_count += variant.production ? 1U : 0U;
    }
    if (production_count != 1U || !variants.front().production ||
        keysearcher::sycl_provider::find_performance_variant("unknown") !=
            nullptr) {
        std::cerr << "SYCL performance variant lookup contract failed\n";
        return 1;
    }
    return 0;
}
