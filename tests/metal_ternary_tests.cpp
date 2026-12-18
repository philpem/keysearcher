/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Exhaustive host check for the Boolean expressions compiled into the Metal
 * kernel. The three input words contain every one-bit input assignment four
 * times, so a single comparison checks the complete truth table in parallel.
 * All 256 template values are instantiated to cover both optimized forms and
 * the portable fallback.
 */
#include "metal/ternary.hpp"

#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

template <unsigned char TruthTable>
std::uint32_t reference_ternary(
    std::uint32_t input2, std::uint32_t input1, std::uint32_t input0)
{
    std::uint32_t result = 0U;
    for (unsigned assignment = 0U; assignment < 8U; ++assignment) {
        if ((TruthTable & (1U << assignment)) == 0U) {
            continue;
        }
        const std::uint32_t mask2 =
            (assignment & 4U) != 0U ? input2 : ~input2;
        const std::uint32_t mask1 =
            (assignment & 2U) != 0U ? input1 : ~input1;
        const std::uint32_t mask0 =
            (assignment & 1U) != 0U ? input0 : ~input0;
        result |= mask2 & mask1 & mask0;
    }
    return result;
}

template <unsigned TruthTable>
bool check_truth_tables()
{
    constexpr std::uint32_t kInput0 = UINT32_C(0xAAAAAAAA);
    constexpr std::uint32_t kInput1 = UINT32_C(0xCCCCCCCC);
    constexpr std::uint32_t kInput2 = UINT32_C(0xF0F0F0F0);
    constexpr unsigned char kTable =
        static_cast<unsigned char>(TruthTable);
    const std::uint32_t expected =
        reference_ternary<kTable>(kInput2, kInput1, kInput0);
    const std::uint32_t actual =
        keysearcher::metal_backend::ternary_expression<kTable>(
            kInput2, kInput1, kInput0);
    if (actual != expected) {
        std::cerr << "Metal ternary expression 0x" << std::hex
                  << std::setw(2) << std::setfill('0') << TruthTable
                  << " produced 0x" << std::setw(8) << actual
                  << "; expected 0x" << std::setw(8) << expected << '\n';
        return false;
    }
    if constexpr (TruthTable < 255U) {
        return check_truth_tables<TruthTable + 1U>();
    }
    return true;
}

}  // namespace

int main()
{
    return check_truth_tables<0U>() ? EXIT_SUCCESS : EXIT_FAILURE;
}
