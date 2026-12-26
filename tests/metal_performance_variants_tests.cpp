/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-only validation of the Metal offline experiment matrix. Keeping this
 * independent of Metal permits every CI platform to reject ambiguous IDs,
 * invalid launch shapes, misaligned threadgroup allocations, oversized
 * fingerprints, or accidental changes to the production policy.
 */
#include "metal/performance_variants.hpp"

#include <keysearcher/gpu_provider.h>

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

int main()
{
    using namespace keysearcher::metal_backend;
    unsigned production_count = 0U;
    for (std::size_t index = 0; index < kPerformanceVariants.size(); ++index) {
        const PerformanceVariant& variant = kPerformanceVariants[index];
        production_count += variant.production ? 1U : 0U;
        if (variant.id.empty() || variant.display_name.empty() ||
            variant.work_capacity == 0U || variant.thread_group_size == 0U ||
            (kPerformanceBenchmarkWorkRecords * 128U) %
                    variant.thread_group_size != 0U) {
            std::cerr << "invalid Metal performance variant " << variant.id
                      << '\n';
            return EXIT_FAILURE;
        }
        const std::size_t tg_bytes =
            dynamic_threadgroup_memory_bytes(variant.threadgroup_storage);
        if ((tg_bytes % 16U) != 0U || tg_bytes > 32768U) {
            std::cerr << "invalid Metal threadgroup memory length for "
                      << variant.id << ": " << tg_bytes << '\n';
            return EXIT_FAILURE;
        }
        if (!is_valid_storage_policy(variant)) {
            std::cerr << "invalid Metal storage policy for " << variant.id
                      << '\n';
            return EXIT_FAILURE;
        }
        const std::size_t expected_tg_bytes =
            variant.threadgroup_storage == ThreadgroupStorage::none ? 0U :
            variant.threadgroup_storage ==
                ThreadgroupStorage::keys_row_major_wg128 ? 28672U :
            variant.threadgroup_storage ==
                ThreadgroupStorage::keys_plane_major_wg64 ? 14336U :
            variant.threadgroup_storage ==
                ThreadgroupStorage::keys_and_data_plane_wg64 ? 30720U : 15360U;
        if (tg_bytes != expected_tg_bytes) {
            std::cerr << "unexpected Metal threadgroup bytes for "
                      << variant.id << ": " << tg_bytes << '\n';
            return EXIT_FAILURE;
        }
        const std::string max_fingerprint = variant.production
            ? "metal-bitslice-v3.apple99.private128.batch512"
            : "metal-bitslice-v3.apple99.exp." + std::string(variant.id);
        if (max_fingerprint.size() >= KEYSEARCHER_GPU_VERSION_CAPACITY) {
            std::cerr << "Metal fingerprint exceeds ABI capacity: "
                      << max_fingerprint << '\n';
            return EXIT_FAILURE;
        }
        if (!find_performance_variant(variant.id)) {
            std::cerr << "Metal performance variant lookup failed for "
                      << variant.id << '\n';
            return EXIT_FAILURE;
        }
        for (std::size_t earlier = 0; earlier < index; ++earlier) {
            if (kPerformanceVariants[earlier].id == variant.id) {
                std::cerr << "duplicate Metal performance variant "
                          << variant.id << '\n';
                return EXIT_FAILURE;
            }
        }
    }
    if (production_count != 1U ||
        kPerformanceVariants.front().id != kProductionVariant.id ||
        !kProductionVariant.production ||
        kProductionVariant.threadgroup_storage != ThreadgroupStorage::none ||
        kProductionVariant.round_state_storage != RoundStateStorage::baseline ||
        find_performance_variant("missing-metal-variant")) {
        std::cerr << "Metal production performance-variant policy changed\n";
        return EXIT_FAILURE;
    }
    PerformanceVariant mismatched = kProductionVariant;
    mismatched.threadgroup_storage =
        ThreadgroupStorage::keys_and_data_plane_wg64;
    if (is_valid_storage_policy(mismatched)) {
        std::cerr << "mismatched Metal storage policy was accepted\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
