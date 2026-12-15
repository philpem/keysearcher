/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * HIP launch and match-recording code for the shared 32-lane word-bitsliced
 * CMD05 implementation. One block owns one bounded fibre work record and one
 * work item evaluates up to 32 candidates.
 */
#include "kernel.hpp"

#include "../../src/gpu/execution_profiles.hpp"
#include "device_core.hpp"
#include "../../src/cpu_cmd05_constants.h"

#include <hip/hip_runtime.h>

#include <limits>
#include <stdexcept>

namespace keysearcher::hip_provider {
namespace {

constexpr std::size_t kKeyPlaneCount = 56U;

/* The cipher core addresses a work item's key as a one-dimensional collection
 * of planes. HIP stores that collection plane-major in local data share (LDS)
 * memory so adjacent work items in a wavefront access adjacent banks when they
 * read the same plane. The view preserves the core's indexed-key interface
 * without exposing the HIP-specific physical layout to shared cipher code. */
class KeyPlaneView {
public:
    __device__ explicit KeyPlaneView(std::uint32_t* first_plane)
        : first_plane_(first_plane)
    {
    }

    __device__ std::uint32_t& operator[](std::size_t plane)
    {
        return first_plane_[
            plane * gpu::kHipExecutionProfile.work_group_size];
    }

    __device__ const std::uint32_t& operator[](std::size_t plane) const
    {
        return first_plane_[
            plane * gpu::kHipExecutionProfile.work_group_size];
    }

private:
    std::uint32_t* first_plane_;
};

__device__ __constant__ std::uint8_t kRoundRotations[24] = {
    cmd05_round_key[0],  cmd05_round_key[1],  cmd05_round_key[2],
    cmd05_round_key[3],  cmd05_round_key[4],  cmd05_round_key[5],
    cmd05_round_key[6],  cmd05_round_key[7],  cmd05_round_key[8],
    cmd05_round_key[9],  cmd05_round_key[10], cmd05_round_key[11],
    cmd05_round_key[12], cmd05_round_key[13], cmd05_round_key[14],
    cmd05_round_key[15], cmd05_round_key[16], cmd05_round_key[17],
    cmd05_round_key[18], cmd05_round_key[19], cmd05_round_key[20],
    cmd05_round_key[21], cmd05_round_key[22], cmd05_round_key[23],
};

__device__ __constant__ std::uint8_t kRoundModes[24] = {
    cmd05_round_mode[0],  cmd05_round_mode[1],  cmd05_round_mode[2],
    cmd05_round_mode[3],  cmd05_round_mode[4],  cmd05_round_mode[5],
    cmd05_round_mode[6],  cmd05_round_mode[7],  cmd05_round_mode[8],
    cmd05_round_mode[9],  cmd05_round_mode[10], cmd05_round_mode[11],
    cmd05_round_mode[12], cmd05_round_mode[13], cmd05_round_mode[14],
    cmd05_round_mode[15], cmd05_round_mode[16], cmd05_round_mode[17],
    cmd05_round_mode[18], cmd05_round_mode[19], cmd05_round_mode[20],
    cmd05_round_mode[21], cmd05_round_mode[22], cmd05_round_mode[23],
};

__device__ __forceinline__ void record_match(
    std::uint64_t group, std::uint32_t candidate, const std::uint8_t key[7],
    std::uint64_t* match_count, gpu::FibreMatch* matches)
{
    const unsigned long long slot = atomicAdd(
        reinterpret_cast<unsigned long long*>(match_count), 1ULL);
    if (slot >= gpu::kFibreMatchCapacity) {
        return;
    }
    matches[slot].group = group;
    matches[slot].candidate = candidate;
#pragma unroll
    for (unsigned byte = 0U; byte < 7U; ++byte) {
        matches[slot].key[byte] = key[byte];
    }
}

__global__ void bitslice_search_kernel(
    const gpu::FibreWork* work, const std::uint16_t* pair_choices,
    const std::uint8_t* target, std::uint64_t* match_count,
    gpu::FibreMatch* matches)
{
    __shared__ gpu::FibreWork item;
    __shared__ std::uint32_t
        key_planes[kKeyPlaneCount]
                  [gpu::kHipExecutionProfile.work_group_size];

    if (threadIdx.x == 0U) {
        item = work[blockIdx.x];
    }
    __syncthreads();

    const std::uint32_t first_local = threadIdx.x * 32U;
    if (first_local >= item.candidate_count) {
        return;
    }

    KeyPlaneView key(&key_planes[0][threadIdx.x]);
    std::uint32_t data[8][8];
    std::uint32_t active = HipBitsliceCore::bitslice_load_fibre_group(
        item, pair_choices, first_local, key, data);
    active = HipBitsliceCore::bitslice_finish_after_first_round(
        key, data, active, true, kRoundRotations,
        kRoundModes, target);

    while (active != 0U) {
        const unsigned lane = static_cast<unsigned>(__ffs(active) - 1);
        std::uint8_t key[7];
#pragma unroll
        for (unsigned byte = 0U; byte < 7U; ++byte) {
            std::uint8_t value = 0U;
#pragma unroll
            for (unsigned bit = 0U; bit < 8U; ++bit) {
                value |= static_cast<std::uint8_t>(
                    ((key[byte * 8U + bit] >> lane) & 1U)
                    << bit);
            }
            key[byte] = value;
        }
        record_match(item.group, item.first_candidate + first_local + lane,
                     key, match_count, matches);
        active &= active - 1U;
    }
}

}  // namespace

void launch_bitslice_search(const gpu::FibreWork* work,
                            std::size_t work_count,
                            const std::uint16_t* pair_choices,
                            const std::uint8_t* target,
                            std::uint64_t* match_count,
                            gpu::FibreMatch* matches,
                            hipStream_t stream)
{
    if (work_count == 0U ||
        work_count > std::numeric_limits<unsigned>::max()) {
        throw std::invalid_argument("HIP launch work count is out of range");
    }
    const unsigned blocks = static_cast<unsigned>(work_count);
    hipLaunchKernelGGL(bitslice_search_kernel, dim3(blocks),
                       dim3(gpu::kHipExecutionProfile.work_group_size),
                       0U, stream, work, pair_choices, target, match_count,
                       matches);
}

}  // namespace keysearcher::hip_provider
