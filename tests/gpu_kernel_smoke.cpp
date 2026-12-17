/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small differential correctness suite for GPU search kernels. The fixtures
 * deliberately cover a non-zero one-candidate fibre and candidate 32 of a
 * 33-candidate fibre, so both complete and partial bitslice words execute.
 * Positive and negative expectations are enumerated independently with the
 * portable CMD05 implementation before the provider is invoked.
 */
#include "gpu_kernel_smoke.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace keysearcher::test {
namespace {

struct SmokeVector {
    std::string_view name;
    std::uint64_t group;
    cmd05::Output target;
    std::vector<cmd05::Key> expected_candidates;
};

std::string key_hex(const cmd05::Key& key)
{
    std::ostringstream text;
    text << std::hex << std::setfill('0');
    for (const std::uint8_t byte : key) {
        text << std::setw(2) << static_cast<unsigned>(byte);
    }
    return text.str();
}

std::string keys_hex(const std::vector<cmd05::Key>& keys)
{
    std::ostringstream text;
    text << '[';
    for (std::size_t index = 0U; index < keys.size(); ++index) {
        if (index != 0U) {
            text << ", ";
        }
        text << key_hex(keys[index]);
    }
    text << ']';
    return text.str();
}

std::vector<cmd05::Key> reference_matches(
    std::uint64_t group, const cmd05::Output& target)
{
    std::vector<cmd05::Key> matches;
    const std::uint32_t candidate_count = cmd05::fibre_size(group);
    for (std::uint32_t ordinal = 0U; ordinal < candidate_count; ++ordinal) {
        const cmd05::Key key = cmd05::key_for_ordinal(group, ordinal);
        if (cmd05::verifies(key, target)) {
            matches.push_back(key);
        }
    }
    return matches;
}

SmokeVector positive_vector(std::string_view name, std::uint64_t group,
                            std::uint32_t expected_ordinal)
{
    const cmd05::Key expected_key =
        cmd05::key_for_ordinal(group, expected_ordinal);
    const cmd05::Output target = cmd05::transform(expected_key);
    std::vector<cmd05::Key> expected = reference_matches(group, target);
    if (std::find(expected.begin(), expected.end(), expected_key) ==
        expected.end()) {
        throw std::runtime_error(
            "GPU kernel smoke fixture omitted positive key " +
            key_hex(expected_key));
    }
    return SmokeVector{name, group, target, std::move(expected)};
}

SmokeVector negative_vector(std::string_view name, std::uint64_t group,
                            const cmd05::Output& target)
{
    std::vector<cmd05::Key> expected = reference_matches(group, target);
    if (!expected.empty()) {
        throw std::runtime_error(
            "GPU kernel smoke negative fixture unexpectedly contains key " +
            key_hex(expected.front()));
    }
    return SmokeVector{name, group, target, {}};
}

std::vector<SmokeVector> smoke_vectors()
{
    /* All mirrored byte pairs sum to 510, so this non-zero key is the sole
     * member of its fibre. It is a compact reconstruction and reset check. */
    constexpr cmd05::Key kSingleCandidateKey = {
        0xFFU, 0xFFU, 0xFFU, 0xA5U, 0xFFU, 0xFFU, 0xFFU,
    };
    const std::uint64_t single_group =
        cmd05::encode_fibre_group(kSingleCandidateKey);
    if (cmd05::fibre_size(single_group) != 1U ||
        cmd05::ordinal_for_key(kSingleCandidateKey) != 0U) {
        throw std::runtime_error(
            "GPU kernel smoke single-candidate fixture is not canonical");
    }

    /* One mirrored pair has 33 choices and the others have one. Ordinal 32 is
     * therefore the first lane of the second bitslice word. */
    constexpr cmd05::Key kBoundaryFibreMember = {
        0x00U, 0x00U, 0x20U, 0x3CU, 0x00U, 0x00U, 0x00U,
    };
    const std::uint64_t boundary_group =
        cmd05::encode_fibre_group(kBoundaryFibreMember);
    if (cmd05::fibre_size(boundary_group) != 33U) {
        throw std::runtime_error(
            "GPU kernel smoke boundary fixture does not contain 33 candidates");
    }

    constexpr cmd05::Key kForeignKey = {
        0x12U, 0x34U, 0x56U, 0x78U, 0x9AU, 0xBCU, 0xDEU,
    };
    const cmd05::Output negative_target = cmd05::transform(kForeignKey);

    std::vector<SmokeVector> vectors;
    vectors.reserve(4U);
    vectors.push_back(positive_vector(
        "nonzero-single-positive", single_group, 0U));
    vectors.push_back(negative_vector(
        "nonzero-single-negative", single_group, negative_target));
    vectors.push_back(positive_vector(
        "second-word-positive", boundary_group, 32U));
    vectors.push_back(negative_vector(
        "second-word-negative", boundary_group, negative_target));
    return vectors;
}

[[noreturn]] void fail(std::string_view backend_name,
                       std::string_view vector_name,
                       const std::string& explanation)
{
    throw std::runtime_error(std::string(backend_name) + " GPU kernel smoke " +
                             std::string(vector_name) + " failed: " +
                             explanation);
}

void check_vector(GpuKernelSearchRunner& runner,
                  std::string_view backend_name,
                  const SmokeVector& vector)
{
    const GpuKernelSearchEvidence actual = runner.search(
        vector.group, vector.group + 1U, vector.target);
    const std::uint64_t expected_tested = cmd05::fibre_size(vector.group);
    if (actual.candidates_tested != expected_tested) {
        fail(backend_name, vector.name,
             "tested " + std::to_string(actual.candidates_tested) +
                 " candidates; expected " +
                 std::to_string(expected_tested));
    }
    if (actual.candidates_found != actual.candidates.size()) {
        fail(backend_name, vector.name,
             "reported " + std::to_string(actual.candidates_found) +
                 " candidates but delivered " +
                 std::to_string(actual.candidates.size()) + " callback(s)");
    }
    if (actual.candidates != vector.expected_candidates) {
        fail(backend_name, vector.name,
             "candidate callbacks disagree with the portable reference; "
             "expected " + keys_hex(vector.expected_candidates) +
             ", received " + keys_hex(actual.candidates));
    }
    if (actual.progress != std::vector<std::uint64_t>{1U}) {
        fail(backend_name, vector.name,
             "did not report exactly one completed fibre");
    }
}

}  // namespace

void run_gpu_kernel_smoke(GpuKernelSearchRunner& runner,
                          std::string_view backend_name)
{
    for (const SmokeVector& vector : smoke_vectors()) {
        check_vector(runner, backend_name, vector);
    }
}

}  // namespace keysearcher::test
