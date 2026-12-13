/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host compilation and fixed-vector check for the provider-neutral bitsliced
 * core. The simple ternary policy is intentionally independent of CUDA and
 * proves that the shared algorithm has no vendor-language dependency.
 */
#include "gpu/fibre_schedule.hpp"

#include <keysearcher/cmd05.hpp>

#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

struct PortablePrimitive {
    using Word = std::uint32_t;

    template <std::uint8_t TruthTable>
    static inline Word ternary(Word input2, Word input1, Word input0)
    {
        Word result = 0;
        for (unsigned assignment = 0; assignment < 8; ++assignment) {
            const Word mask2 = (assignment & 4U) != 0 ? input2 : ~input2;
            const Word mask1 = (assignment & 2U) != 0 ? input1 : ~input1;
            const Word mask0 = (assignment & 1U) != 0 ? input0 : ~input0;
            if ((TruthTable & (1U << assignment)) != 0) {
                result |= mask2 & mask1 & mask0;
            }
        }
        return result;
    }
};

}  // namespace

#define KEYSEARCHER_GPU_DEVICE_INLINE inline
#define KEYSEARCHER_GPU_UNROLL
#define KEYSEARCHER_GPU_NO_UNROLL
#include "gpu/bitslice_core.hpp"
#undef KEYSEARCHER_GPU_NO_UNROLL
#undef KEYSEARCHER_GPU_UNROLL
#undef KEYSEARCHER_GPU_DEVICE_INLINE

namespace {

using PortableCore = keysearcher::gpu::BitsliceCore<PortablePrimitive>;

constexpr std::uint8_t kRoundRotations[24] = {
    1, 6, 2, 5, 1, 4, 0, 3, 6, 4, 0, 2,
    1, 0, 2, 5, 1, 3, 4, 3, 6, 5, 5, 2,
};
constexpr std::uint8_t kRoundModes[24] = {
    0xE1, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0xE1,
};

bool check_target(const keysearcher::cmd05::Output& target,
                  std::uint32_t expected_matches)
{
    constexpr std::uint64_t kGroup = UINT64_C(0x12F684C26);
    const keysearcher::gpu::FibreDomain domain =
        keysearcher::gpu::build_fibre_domain(
            keysearcher::gpu::full_byte_positions());
    keysearcher::gpu::FibreWorkSource source(domain, kGroup, 1);
    keysearcher::gpu::FibreWork work{};
    if (!source.next(&work, 32) || work.candidate_count != 32U) {
        std::cerr << "portable GPU test could not construct 32 candidates\n";
        return false;
    }
    const keysearcher::cmd05::Key first_key =
        keysearcher::cmd05::key_for_ordinal(kGroup, 0);
    work.first_round_output =
        keysearcher::cmd05::first_round_output(first_key);

    std::uint32_t key_planes[56]{};
    std::uint32_t data[8][8]{};
    const std::uint32_t valid = PortableCore::bitslice_load_fibre_group(
        work, domain.pair_choices.data(), 0, key_planes, data);
    const std::uint32_t matches =
        PortableCore::bitslice_finish_after_first_round(
            key_planes, data, valid, true, kRoundRotations, kRoundModes,
            target.data());
    if (valid != UINT32_MAX || matches != expected_matches) {
        std::cerr << "portable GPU lane result mismatch: expected 0x"
                  << std::hex << expected_matches << ", actual 0x" << matches
                  << '\n';
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    constexpr std::uint64_t kGroup = UINT64_C(0x12F684C26);
    constexpr std::uint32_t kTargetLane = 17;
    const keysearcher::cmd05::Key key =
        keysearcher::cmd05::key_for_ordinal(kGroup, kTargetLane);
    const keysearcher::cmd05::Output positive =
        keysearcher::cmd05::transform(key);
    keysearcher::cmd05::Output negative = positive;
    negative[0] ^= 1U;
    return check_target(positive, 1U << kTargetLane) &&
                   check_target(negative, 0U)
        ? EXIT_SUCCESS : EXIT_FAILURE;
}
