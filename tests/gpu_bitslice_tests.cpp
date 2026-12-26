/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host compilation, generated-network truth-table checks and a fixed-vector
 * check for the provider-neutral bitsliced core. The simple ternary policy is
 * intentionally independent of CUDA and proves that the shared algorithm has
 * no vendor-language dependency.
 */
#include "gpu/fibre_schedule.hpp"

#include <keysearcher/cmd05.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

struct PortablePrimitive {
    using Word = std::uint32_t;
    enum { kTernaryIsNative = false };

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

/* Compile the generated composite networks independently of BitsliceCore so
 * their complete ten-input truth tables can be checked directly. */
struct CompositeNetworkVerifier {
    using Word = std::uint32_t;

    template <std::uint8_t TruthTable>
    static Word ternary(Word input2, Word input1, Word input0)
    {
        return PortablePrimitive::ternary<TruthTable>(
            input2, input1, input0);
    }

#define KEYSEARCHER_GPU_DEVICE_INLINE inline
#define KEYSEARCHER_GPU_PRIVATE
#include "gpu/bitslice_composite_sbox_networks.inc"
#undef KEYSEARCHER_GPU_PRIVATE
#undef KEYSEARCHER_GPU_DEVICE_INLINE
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

/* Exercise both cost policies with the same portable primitive. CUDA selects
 * the composite path; HIP and SYCL retain the explicit-select path. */
using PortableCompositeCore =
    keysearcher::gpu::BitsliceCore<PortablePrimitive, true>;
using PortableExplicitSelectCore =
    keysearcher::gpu::BitsliceCore<PortablePrimitive, false>;
using PortableCompactRoundCore =
    keysearcher::gpu::BitsliceCore<PortablePrimitive, false, true>;

constexpr std::uint8_t kRoundRotations[24] = {
    1, 6, 2, 5, 1, 4, 0, 3, 6, 4, 0, 2,
    1, 0, 2, 5, 1, 3, 4, 3, 6, 5, 5, 2,
};
constexpr std::uint8_t kRoundModes[24] = {
    0xE1, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0xE1,
};

bool composite_sbox_reference(std::uint64_t table, unsigned raw_input)
{
    std::array<unsigned, 10> bit{};
    for (unsigned index = 0; index < bit.size(); ++index)
        bit[index] = (raw_input >> index) & 1U;

    const unsigned input1 = bit[1] != 0U ? bit[2] : bit[3];
    const unsigned input4 = bit[6] != 0U ? bit[7] : bit[8];
    const unsigned sbox_index = bit[0] | (input1 << 1U) |
        (bit[4] << 2U) | (bit[5] << 3U) | (input4 << 4U) |
        (bit[9] << 5U);
    return ((table >> sbox_index) & 1U) != 0U;
}

using CompositeSbox = std::uint32_t (*)(
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
    std::uint32_t, std::uint32_t);

bool check_composite_sbox(const char* name, std::uint64_t table,
                          CompositeSbox function)
{
    for (unsigned raw_input = 0; raw_input < 1024U; ++raw_input) {
        std::array<std::uint32_t, 10> input{};
        for (unsigned index = 0; index < input.size(); ++index) {
            input[index] = 0U - ((raw_input >> index) & 1U);
        }

        const std::uint32_t actual = function(
            input[0], input[1], input[2], input[3], input[4],
            input[5], input[6], input[7], input[8], input[9]);
        const bool expected = composite_sbox_reference(table, raw_input);
        if (((actual & 1U) != 0U) != expected) {
            std::cerr << name << " mismatch for raw input 0x" << std::hex
                      << raw_input << ": expected " << expected
                      << ", actual " << (actual & 1U) << '\n';
            return false;
        }
    }
    return true;
}

/* Exhaustively check all 64 six-input assignments of the co-synthesised S-box 5
 * network against the authoritative output and feedback tables in src/nlf.cpp. */
bool check_composite_sbox5()
{
    constexpr std::uint64_t kOutputTable = UINT64_C(0xBF7CC80120916E7F);
    constexpr std::uint64_t kFeedbackTable = UINT64_C(0x89F16F487662067E);
    for (unsigned index = 0; index < 64U; ++index) {
        std::array<std::uint32_t, 6> input{};
        for (unsigned bit = 0; bit < input.size(); ++bit) {
            input[bit] = 0U - ((index >> bit) & 1U);
        }
        std::uint32_t output = 0;
        std::uint32_t feedback = 0;
        CompositeNetworkVerifier::bitslice_composite_sbox5(
            input[0], input[1], input[2], input[3], input[4], input[5],
            &output, &feedback);
        const bool expected_output = ((kOutputTable >> index) & 1U) != 0U;
        const bool expected_feedback = ((kFeedbackTable >> index) & 1U) != 0U;
        if (((output & 1U) != 0U) != expected_output ||
            ((feedback & 1U) != 0U) != expected_feedback) {
            std::cerr << "composite S-box 5 mismatch for input 0x" << std::hex
                      << index << '\n';
            return false;
        }
    }
    return true;
}

/* Exhaustively verify every native-ternary S-box network (all 1,024 raw inputs
 * for S1..S4 and all 64 inputs for both outputs of S5) against the reference
 * truth tables in src/nlf.cpp. */
bool check_composite_sboxes()
{
    return check_composite_sbox(
               "composite S-box 1", UINT64_C(0xDE21F58480BF0B76),
               CompositeNetworkVerifier::bitslice_composite_sbox1) &&
        check_composite_sbox(
               "composite S-box 2", UINT64_C(0x4E8D36B867946279),
               CompositeNetworkVerifier::bitslice_composite_sbox2) &&
        check_composite_sbox(
               "composite S-box 3", UINT64_C(0xD089BE5A3DCB5027),
               CompositeNetworkVerifier::bitslice_composite_sbox3) &&
        check_composite_sbox(
               "composite S-box 4", UINT64_C(0xC731CE5272B806CF),
               CompositeNetworkVerifier::bitslice_composite_sbox4) &&
        check_composite_sbox5();
}

template <typename Core>
bool check_target(const char* path, const keysearcher::cmd05::Output& target,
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
    const std::uint32_t valid = Core::bitslice_load_fibre_group(
        work, domain.pair_choices.data(), 0, key_planes, data);
    const std::uint32_t matches =
        Core::bitslice_finish_after_first_round(
            key_planes, data, valid, true, kRoundRotations, kRoundModes,
            target.data());
    if (valid != UINT32_MAX || matches != expected_matches) {
        std::cerr << path << " portable GPU lane result mismatch: expected 0x"
                  << std::hex << expected_matches << ", actual 0x"
                  << matches << '\n';
        return false;
    }

    /* Verify the round-7 split entry point in both directions: every full-match
     * lane must survive the round-7 byte filter, and flipping byte 7 must
     * reject every such lane. */
    std::uint32_t round7_data[8][8]{};
    const std::uint32_t round7_valid = Core::bitslice_load_fibre_group(
        work, domain.pair_choices.data(), 0, key_planes, round7_data);
    const std::uint32_t round7_mask = Core::bitslice_run_through_round7(
        key_planes, round7_data, round7_valid, kRoundRotations, kRoundModes,
        target[7]);
    if ((round7_mask & expected_matches) != expected_matches) {
        std::cerr << path << " round-7 filter dropped an expected matching lane\n";
        return false;
    }
    if (expected_matches != 0U) {
        std::uint32_t flipped_data[8][8]{};
        const std::uint32_t flipped_valid = Core::bitslice_load_fibre_group(
            work, domain.pair_choices.data(), 0, key_planes, flipped_data);
        const std::uint32_t flipped_mask = Core::bitslice_run_through_round7(
            key_planes, flipped_data, flipped_valid, kRoundRotations,
            kRoundModes, static_cast<std::uint8_t>(target[7] ^ 1U));
        if ((flipped_mask & expected_matches) != 0U) {
            std::cerr << path << " round-7 filter accepted a mismatched byte 7\n";
            return false;
        }
    }
    return true;
}

template <std::size_t WorkGroupSize>
struct PortablePlaneMajorKeys {
    std::uint32_t* base;

    std::uint32_t& operator[](std::size_t plane) const
    {
        return base[plane * WorkGroupSize];
    }
};

template <std::size_t WorkGroupSize>
struct PortablePlaneMajorDataRow {
    std::uint32_t* base;

    std::uint32_t& operator[](std::size_t bit) const
    {
        return base[bit * WorkGroupSize];
    }
};

template <std::size_t WorkGroupSize>
struct PortablePlaneMajorData {
    std::uint32_t* base;

    PortablePlaneMajorDataRow<WorkGroupSize> operator[](std::size_t byte) const
    {
        return PortablePlaneMajorDataRow<WorkGroupSize>{
            base + byte * 8U * WorkGroupSize};
    }
};

bool check_plane_major_storage(const char* path,
                               const keysearcher::cmd05::Output& target,
                               std::uint32_t expected_matches)
{
    constexpr std::uint64_t kGroup = UINT64_C(0x12F684C26);
    constexpr std::size_t kWorkGroupSize = 64U;
    constexpr std::size_t kThreadIndex = 19U;
    const keysearcher::gpu::FibreDomain domain =
        keysearcher::gpu::build_fibre_domain(
            keysearcher::gpu::full_byte_positions());
    keysearcher::gpu::FibreWorkSource source(domain, kGroup, 1);
    keysearcher::gpu::FibreWork work{};
    if (!source.next(&work, 32) || work.candidate_count != 32U) {
        std::cerr << "portable GPU test could not construct 32 candidates\n";
        return false;
    }
    work.first_round_output = keysearcher::cmd05::first_round_output(
        keysearcher::cmd05::key_for_ordinal(kGroup, 0));

    std::array<std::uint32_t, (56U + 64U) * kWorkGroupSize> storage{};
    PortablePlaneMajorKeys<kWorkGroupSize> key_planes{
        storage.data() + kThreadIndex};
    PortablePlaneMajorData<kWorkGroupSize> data_planes{
        storage.data() + 56U * kWorkGroupSize + kThreadIndex};

    const std::uint32_t valid =
        PortableCompactRoundCore::bitslice_load_fibre_group(
            work, domain.pair_choices.data(), 0, key_planes, data_planes);
    const std::uint32_t matches =
        PortableCompactRoundCore::bitslice_finish_after_first_round(
            key_planes, data_planes, valid, true, kRoundRotations, kRoundModes,
            target.data());
    if (valid != UINT32_MAX || matches != expected_matches) {
        std::cerr << path << " portable GPU lane result mismatch: expected 0x"
                  << std::hex << expected_matches << ", actual 0x"
                  << matches << '\n';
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
    const bool success = check_composite_sboxes() &&
        check_target<PortableCompositeCore>(
            "composite", positive, 1U << kTargetLane) &&
        check_target<PortableCompositeCore>("composite", negative, 0U) &&
        check_target<PortableExplicitSelectCore>(
            "explicit-select", positive, 1U << kTargetLane) &&
        check_target<PortableExplicitSelectCore>(
            "explicit-select", negative, 0U) &&
        check_target<PortableCompactRoundCore>(
            "compact-round", positive, 1U << kTargetLane) &&
        check_target<PortableCompactRoundCore>(
            "compact-round", negative, 0U) &&
        check_plane_major_storage(
            "compact-plane-major", positive, 1U << kTargetLane) &&
        check_plane_major_storage(
            "compact-plane-major", negative, 0U);
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
