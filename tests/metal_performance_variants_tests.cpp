/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-only validation of the Metal offline experiment matrix. Keeping this
 * independent of Metal permits every CI platform to reject ambiguous IDs,
 * invalid launch shapes, or accidental changes to the production policy.
 */
#include "metal/performance_variants.hpp"

#include <cstdlib>
#include <iostream>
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
        if (variant.key_plane_storage ==
                KeyPlaneStorage::threadgroup_row_major &&
            (variant.thread_group_size != 128U ||
             variant.kernel_inputs != KernelInputs::thread_local_copy ||
             variant.round_state_storage != RoundStateStorage::baseline)) {
            std::cerr << "invalid Metal threadgroup key-plane variant "
                      << variant.id << '\n';
            return EXIT_FAILURE;
        }
        if (variant.round_state_storage == RoundStateStorage::compact &&
            (variant.key_plane_storage != KeyPlaneStorage::thread_private ||
             variant.kernel_inputs != KernelInputs::thread_local_copy)) {
            std::cerr << "invalid Metal compact-state variant "
                      << variant.id << '\n';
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
        kProductionVariant.key_plane_storage !=
            KeyPlaneStorage::thread_private ||
        kProductionVariant.round_state_storage != RoundStateStorage::baseline ||
        kThreadgroupKeyPlaneBytes != 28672U ||
        find_performance_variant("missing-metal-variant")) {
        std::cerr << "Metal production performance-variant policy changed\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
