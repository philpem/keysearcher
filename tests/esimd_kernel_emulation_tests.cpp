/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side CPU emulation of the actual SYCL ESIMD bfn diagnostic kernel.
 * The provider header is compiled unchanged against the stub SYCL/ESIMD
 * surface in tests/emulated_sycl and executed over the same work records the
 * SYCL provider builds. This catches data-layout, SLM proxy, lane-masking and
 * survivor-extraction defects without an Intel GPU or oneAPI compiler.
 *
 * Hardware code generation, ESIMD runtime semantics and device performance
 * remain covered only by physical Intel Level Zero qualification.
 */
#include "../providers/sycl/esimd_kernel.hpp"

#include "cpu_cmd05_constants.h"
#include "gpu/fibre_batch_prep.hpp"
#include "gpu/fibre_schedule.hpp"

#include <keysearcher/cmd05.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace cmd05 = keysearcher::cmd05;
namespace gpu = keysearcher::gpu;
namespace esimd_detail = keysearcher::sycl_provider::esimd_detail;
namespace sycl_provider = keysearcher::sycl_provider;

struct EmulationFixture {
    std::string name;
    std::uint64_t group;
    cmd05::Output target;
    std::vector<cmd05::Key> expected_candidates;
};

/* These fixtures are fixed canonical groups, reference-scanned once to
 * confirm each target has exactly one matching candidate. Re-scanning the
 * 33/729-candidate fibres through the scalar reference on every test run
 * would dominate an unoptimised build (the emulated kernel itself runs in a
 * couple of seconds) without adding coverage. */
EmulationFixture positive_fixture(std::string name, std::uint64_t group,
                                  std::uint32_t expected_ordinal)
{
    const cmd05::Key expected_key =
        cmd05::key_for_ordinal(group, expected_ordinal);
    const cmd05::Output target = cmd05::transform(expected_key);
    if (!cmd05::verifies(expected_key, target)) {
        throw std::runtime_error(
            "ESIMD emulation fixture positive key does not verify");
    }
    return EmulationFixture{std::move(name), group, target, {expected_key}};
}

std::size_t round_up(std::size_t value, std::size_t alignment)
{
    return ((value + alignment - 1U) / alignment) * alignment;
}

void run_emulated_kernel(const gpu::FibreDomain& domain,
                         const std::vector<gpu::FibreWork>& records,
                         const cmd05::Output& target,
                         std::vector<gpu::Round7Survivor>& survivors,
                         std::uint32_t* survivor_count)
{
    const std::size_t logical_work_items = records.size() * 128U;
    const std::size_t esimd_threads =
        logical_work_items / esimd_detail::kEsimdLanes;
    const std::size_t global_threads =
        round_up(esimd_threads, esimd_detail::kEsimdThreadsPerGroup);
    const esimd_detail::EsimdRound7Inputs inputs{
        records.data(),
        domain.pair_choices.data(),
        target[7],
        survivor_count,
        survivors.data(),
        esimd_threads,
    };
    const esimd_detail::EsimdBfn59SlmKeyDataRound7Operation operation{
        inputs};
    for (std::size_t base = 0U; base < global_threads;
         base += esimd_detail::kEsimdThreadsPerGroup) {
        for (std::size_t local = 0U;
             local < esimd_detail::kEsimdThreadsPerGroup; ++local) {
            const sycl::nd_item<1> item(base + local, local);
            operation(item);
        }
    }
}

std::vector<cmd05::Key> collect_matches(
    const gpu::FibreDomain& domain,
    const std::vector<gpu::FibreWork>& records,
    const cmd05::Output& target,
    const std::vector<gpu::Round7Survivor>& survivors,
    std::uint32_t survivor_count)
{
    if (survivor_count >
        static_cast<std::uint32_t>(gpu::kRound7SurvivorCapacity)) {
        throw std::runtime_error(
            "emulated ESIMD kernel overflowed the round-7 survivor buffer");
    }
    std::vector<cmd05::Key> matches;
    for (std::uint32_t index = 0U; index < survivor_count; ++index) {
        const gpu::Round7Survivor& entry = survivors[index];
        if (entry.work_index >= records.size()) {
            throw std::runtime_error(
                "emulated ESIMD survivor has an invalid work index");
        }
        const gpu::FibreWork& record = records[entry.work_index];
        if (entry.local_candidate >= record.candidate_count) {
            throw std::runtime_error(
                "emulated ESIMD survivor has an invalid candidate index");
        }
        std::uint8_t key[7]{};
        sycl_provider::SyclNative59Core::bitslice_unpack_fibre_key(
            record, domain.pair_choices.data(), entry.local_candidate, key);
        std::uint8_t state[8]{};
        for (unsigned byte = 0U; byte < 8U; ++byte) {
            state[byte] = entry.data[byte];
        }
        if (gpu::scalar_verify_rounds6_to_0(
                key, state, cmd05_round_key, cmd05_round_mode,
                target.data())) {
            cmd05::Key match{};
            for (unsigned byte = 0U; byte < 7U; ++byte) {
                match[byte] = key[byte];
            }
            matches.push_back(match);
        }
    }
    return matches;
}

bool check_fixture(const gpu::FibreDomain& domain,
                   const EmulationFixture& fixture)
{
    gpu::FibreWorkSource source(domain, fixture.group, 1U);
    gpu::FibreBatchPreparer preparer(domain);
    std::vector<gpu::FibreWork> records;
    preparer.fill_host_cached(source, records, 16U);

    std::vector<gpu::Round7Survivor> survivors(
        static_cast<std::size_t>(gpu::kRound7SurvivorCapacity));
    std::uint32_t survivor_count = 0U;
    run_emulated_kernel(domain, records, fixture.target, survivors,
                        &survivor_count);
    const std::vector<cmd05::Key> actual =
        collect_matches(domain, records, fixture.target, survivors,
                        survivor_count);

    std::vector<cmd05::Key> expected = fixture.expected_candidates;
    std::vector<cmd05::Key> sorted_actual = actual;
    std::sort(expected.begin(), expected.end());
    std::sort(sorted_actual.begin(), sorted_actual.end());
    if (sorted_actual != expected) {
        std::cerr << "ESIMD emulation fixture '" << fixture.name
                  << "' (group " << fixture.group
                  << ") returned " << actual.size()
                  << " candidate(s); expected " << expected.size() << '\n';
        return false;
    }
    return true;
}

std::vector<EmulationFixture> build_fixtures()
{
    std::vector<EmulationFixture> fixtures;

    /* Exact backend self-test smoke-positive vector that failed on the
     * physical Arc Pro B70 run: group 0 contains only the zero key. */
    constexpr cmd05::Output kDiagnosticTarget{
        0xEEU, 0xF6U, 0xB0U, 0x57U, 0xF9U, 0x2CU, 0x76U, 0x92U,
    };
    const cmd05::Key zero_key{};
    if (cmd05::fibre_size(0U) != 1U ||
        !cmd05::verifies(zero_key, kDiagnosticTarget)) {
        throw std::runtime_error(
            "ESIMD emulation smoke-positive fixture is invalid");
    }
    fixtures.push_back(EmulationFixture{
        "smoke-positive", 0U, kDiagnosticTarget, {zero_key}});

    /* One non-zero candidate, then a 33-candidate fibre whose positive key is
     * the first candidate of the second 32-candidate bitslice word. */
    constexpr cmd05::Key kSingleKey{
        0xFFU, 0xFFU, 0xFFU, 0xA5U, 0xFFU, 0xFFU, 0xFFU,
    };
    fixtures.push_back(positive_fixture(
        "nonzero-single-positive", cmd05::encode_fibre_group(kSingleKey),
        0U));

    constexpr cmd05::Key kBoundaryMember{
        0x00U, 0x00U, 0x20U, 0x3CU, 0x00U, 0x00U, 0x00U,
    };
    const std::uint64_t boundary_group =
        cmd05::encode_fibre_group(kBoundaryMember);
    if (cmd05::fibre_size(boundary_group) != 33U) {
        throw std::runtime_error(
            "ESIMD emulation boundary fixture is not 33 candidates");
    }
    fixtures.push_back(positive_fixture(
        "second-word-positive", boundary_group, 32U));

    /* 9^3 = 729 candidates: the first ESIMD thread evaluates all 16 SIMD
     * lanes, the second thread evaluates a partial final lane, and the
     * positive key is the last candidate of that partial lane. */
    constexpr cmd05::Key kWideFibreMember{
        0x00U, 0x00U, 0x00U, 0x20U, 0x08U, 0x08U, 0x08U,
    };
    const std::uint64_t wide_group =
        cmd05::encode_fibre_group(kWideFibreMember);
    if (cmd05::fibre_size(wide_group) != 729U) {
        throw std::runtime_error(
            "ESIMD emulation wide fixture is not 729 candidates");
    }
    fixtures.push_back(positive_fixture(
        "wide-lane-boundary-positive", wide_group, 728U));
    return fixtures;
}

}  // namespace

int main()
{
    try {
        const gpu::FibreDomain domain =
            gpu::build_fibre_domain(gpu::full_byte_positions());
        for (const EmulationFixture& fixture : build_fixtures()) {
            if (!check_fixture(domain, fixture)) {
                return EXIT_FAILURE;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
