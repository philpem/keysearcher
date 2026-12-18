/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-visible launch boundary for the HIP CMD05 kernel. Allocation,
 * synchronization and error translation are owned by the provider host code.
 */
#pragma once

#include "../../src/gpu/fibre_work.hpp"
#include "performance_variants.hpp"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace keysearcher::hip_provider {

struct KernelResources {
    std::uint32_t registers_per_work_item;
    std::uint64_t private_memory_bytes_per_work_item;
    std::uint64_t static_shared_memory_bytes_per_work_group;
    std::uint64_t dynamic_shared_memory_bytes_per_work_group;
    std::uint32_t maximum_threads_per_work_group;
    std::uint32_t maximum_active_work_groups_per_compute_unit;
};

/* Query the selected code object's resource allocation on the active device.
 * The HIP runtime performs architecture-specific image selection before
 * returning these values. */
KernelResources query_kernel_resources(KernelVariant variant);

void launch_bitslice_search(const gpu::FibreWork* work,
                            std::size_t work_count,
                            const std::uint16_t* pair_choices,
                            const std::uint8_t* target,
                            std::uint64_t* match_count,
                            gpu::FibreMatch* matches,
                            hipStream_t stream,
                            KernelVariant variant = kProductionKernel);

}  // namespace keysearcher::hip_provider
