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
#include <string>

namespace keysearcher::hip_provider {
namespace {

constexpr std::size_t kKeyPlaneCount = 56U;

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

class DynamicPlaneMajorKeyView {
public:
    __device__ DynamicPlaneMajorKeyView(
        std::uint32_t* first_plane, std::size_t plane_stride)
        : first_plane_(first_plane), plane_stride_(plane_stride)
    {
    }

    __device__ std::uint32_t& operator[](std::size_t plane)
    {
        return first_plane_[plane * plane_stride_];
    }

    __device__ const std::uint32_t& operator[](std::size_t plane) const
    {
        return first_plane_[plane * plane_stride_];
    }

private:
    std::uint32_t* first_plane_;
    std::size_t plane_stride_;
};

template <std::size_t PlaneStride>
class FixedPlaneMajorKeyView {
public:
    __device__ explicit FixedPlaneMajorKeyView(std::uint32_t* first_plane)
        : first_plane_(first_plane)
    {
    }

    __device__ std::uint32_t& operator[](std::size_t plane)
    {
        return first_plane_[plane * PlaneStride];
    }

    __device__ const std::uint32_t& operator[](std::size_t plane) const
    {
        return first_plane_[plane * PlaneStride];
    }

private:
    std::uint32_t* first_plane_;
};

template <typename KeyPlanes>
__device__ __forceinline__ void evaluate_segment(
    const gpu::FibreWork& item, const std::uint16_t* pair_choices,
    const std::uint8_t* target, std::uint32_t first_local,
    KeyPlanes key_planes, std::uint64_t* match_count,
    gpu::FibreMatch* matches)
{
    std::uint32_t data[8][8];
    std::uint32_t active = HipBitsliceCore::bitslice_load_fibre_group(
        item, pair_choices, first_local, key_planes, data);
    active = HipBitsliceCore::bitslice_finish_after_first_round(
        key_planes, data, active, true, kRoundRotations, kRoundModes, target);

    while (active != 0U) {
        const unsigned lane = static_cast<unsigned>(__ffs(active) - 1);
        const std::uint32_t local_candidate = first_local + lane;
        std::uint8_t match_key[7];
        /* Matches are rare, so reconstruct the reported key directly from
         * the work record. This keeps its bytes and candidate ordinal tied to
         * the same canonical source and avoids depending on the key-plane
         * storage policy when crossing the device/host boundary. */
        HipBitsliceCore::bitslice_unpack_fibre_key(
            item, pair_choices, local_candidate, match_key);
        record_match(item.group, item.first_candidate + local_candidate,
                     match_key, match_count, matches);
        active &= active - 1U;
    }
}

__global__ void production_row_major_kernel(
    const gpu::FibreWork* work, const std::uint16_t* pair_choices,
    const std::uint8_t* target, std::uint64_t* match_count,
    gpu::FibreMatch* matches)
{
    __shared__ gpu::FibreWork item;
    __shared__ std::uint32_t key_planes[128][56];

    if (threadIdx.x == 0U) {
        item = work[blockIdx.x];
    }
    __syncthreads();

    const std::uint32_t first_local = threadIdx.x * 32U;
    if (first_local >= item.candidate_count) {
        return;
    }

    evaluate_segment(
        item, pair_choices, target, first_local, key_planes[threadIdx.x],
        match_count, matches);
}

/* These experimental entry points differ only in compiler resource policy.
 * Keeping the algorithm and storage layout identical makes their benchmark
 * comparison isolate the effect of launch-bound register allocation. */
__global__ __launch_bounds__(128) void row_major_wg128_launch_bounds_kernel(
    const gpu::FibreWork* work, const std::uint16_t* pair_choices,
    const std::uint8_t* target, std::uint64_t* match_count,
    gpu::FibreMatch* matches)
{
    __shared__ gpu::FibreWork item;
    __shared__ std::uint32_t key_planes[128][56];

    if (threadIdx.x == 0U) {
        item = work[blockIdx.x];
    }
    __syncthreads();

    const std::uint32_t first_local = threadIdx.x * 32U;
    if (first_local >= item.candidate_count) {
        return;
    }
    evaluate_segment(
        item, pair_choices, target, first_local, key_planes[threadIdx.x],
        match_count, matches);
}

/* Plane-major local data share (LDS) storage gives adjacent wavefront work
 * items adjacent banks when they read the same key plane. Dynamic LDS and a
 * runtime stride let one code object test several launch geometries without
 * recompiling this large cipher kernel for every work-group size. Work-group
 * 64 loops over two 32-candidate segments per work item; larger groups retain
 * one-block-per-record scheduling and leave surplus work items inactive. */
__global__ void plane_major_kernel(
    const gpu::FibreWork* work, const std::uint16_t* pair_choices,
    const std::uint8_t* target, std::uint64_t* match_count,
    gpu::FibreMatch* matches)
{
    __shared__ gpu::FibreWork item;
    extern __shared__ std::uint32_t key_planes[];

    if (threadIdx.x == 0U) {
        item = work[blockIdx.x];
    }
    __syncthreads();

    DynamicPlaneMajorKeyView key(
        &key_planes[threadIdx.x], blockDim.x);
    constexpr std::uint32_t kMaximumSegments = 128U;
    for (std::uint32_t segment = threadIdx.x;
         segment < kMaximumSegments;
         segment += blockDim.x) {
        const std::uint32_t first_local = segment * 32U;
        if (first_local >= item.candidate_count) {
            break;
        }
        evaluate_segment(
            item, pair_choices, target, first_local, key,
            match_count, matches);
    }
}

__global__ __launch_bounds__(128) void fixed_plane_major_wg128_kernel(
    const gpu::FibreWork* work, const std::uint16_t* pair_choices,
    const std::uint8_t* target, std::uint64_t* match_count,
    gpu::FibreMatch* matches)
{
    __shared__ gpu::FibreWork item;
    __shared__ std::uint32_t key_planes[56][128];

    if (threadIdx.x == 0U) {
        item = work[blockIdx.x];
    }
    __syncthreads();

    const std::uint32_t first_local = threadIdx.x * 32U;
    if (first_local >= item.candidate_count) {
        return;
    }
    FixedPlaneMajorKeyView<128U> key(&key_planes[0][threadIdx.x]);
    evaluate_segment(
        item, pair_choices, target, first_local, key, match_count, matches);
}

std::size_t dynamic_shared_memory(KernelVariant variant)
{
    constexpr std::size_t kWordBytes = sizeof(std::uint32_t);
    switch (variant) {
    case KernelVariant::plane_major_wg64:
        return kKeyPlaneCount * 64U * kWordBytes;
    case KernelVariant::plane_major_wg128:
        return kKeyPlaneCount * 128U * kWordBytes;
    case KernelVariant::plane_major_wg256:
        return kKeyPlaneCount * 256U * kWordBytes;
    default:
        return 0U;
    }
}

KernelResources inspect_kernel(const void* kernel, unsigned work_group_size,
                               std::size_t dynamic_shared_bytes)
{
    hipFuncAttributes attributes{};
    const hipError_t attribute_status = hipFuncGetAttributes(&attributes, kernel);
    if (attribute_status != hipSuccess) {
        throw std::runtime_error(
            "inspect HIP kernel resources (hip_status=" +
            std::to_string(static_cast<int>(attribute_status)) + "): " +
            hipGetErrorString(attribute_status));
    }
    int active_work_groups = 0;
    const hipError_t occupancy_status =
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &active_work_groups, kernel, static_cast<int>(work_group_size),
            dynamic_shared_bytes);
    if (occupancy_status != hipSuccess || active_work_groups <= 0) {
        throw std::runtime_error(
            "calculate HIP kernel occupancy (hip_status=" +
            std::to_string(static_cast<int>(occupancy_status)) + "): " +
            hipGetErrorString(occupancy_status));
    }
    return KernelResources{
        static_cast<std::uint32_t>(attributes.numRegs),
        static_cast<std::uint64_t>(attributes.localSizeBytes),
        static_cast<std::uint64_t>(attributes.sharedSizeBytes),
        static_cast<std::uint64_t>(dynamic_shared_bytes),
        static_cast<std::uint32_t>(attributes.maxThreadsPerBlock),
        static_cast<std::uint32_t>(active_work_groups),
    };
}

}  // namespace

KernelResources query_kernel_resources(KernelVariant variant)
{
    const std::size_t dynamic_shared_bytes = dynamic_shared_memory(variant);
    switch (variant) {
    case KernelVariant::production_row_major_wg128:
        return inspect_kernel(
            reinterpret_cast<const void*>(production_row_major_kernel),
            128U, dynamic_shared_bytes);
    case KernelVariant::row_major_wg128_launch_bounds:
        return inspect_kernel(
            reinterpret_cast<const void*>(row_major_wg128_launch_bounds_kernel),
            128U,
            dynamic_shared_bytes);
    case KernelVariant::plane_major_wg64:
        return inspect_kernel(
            reinterpret_cast<const void*>(plane_major_kernel), 64U,
            dynamic_shared_bytes);
    case KernelVariant::plane_major_wg128:
        return inspect_kernel(
            reinterpret_cast<const void*>(plane_major_kernel), 128U,
            dynamic_shared_bytes);
    case KernelVariant::plane_major_wg256:
        return inspect_kernel(
            reinterpret_cast<const void*>(plane_major_kernel), 256U,
            dynamic_shared_bytes);
    case KernelVariant::plane_major_fixed_wg128_launch_bounds:
        return inspect_kernel(
            reinterpret_cast<const void*>(
                fixed_plane_major_wg128_kernel),
            128U, dynamic_shared_bytes);
    }
    throw std::invalid_argument("unknown HIP kernel variant");
}

void launch_bitslice_search(const gpu::FibreWork* work,
                            std::size_t work_count,
                            const std::uint16_t* pair_choices,
                            const std::uint8_t* target,
                            std::uint64_t* match_count,
                            gpu::FibreMatch* matches,
                            hipStream_t stream,
                            KernelVariant variant)
{
    if (work_count == 0U ||
        work_count > std::numeric_limits<unsigned>::max()) {
        throw std::invalid_argument("HIP launch work count is out of range");
    }
    const unsigned blocks = static_cast<unsigned>(work_count);
    constexpr std::size_t kWordBytes = sizeof(std::uint32_t);
    switch (variant) {
    case KernelVariant::production_row_major_wg128:
        hipLaunchKernelGGL(
            production_row_major_kernel, dim3(blocks), dim3(128U), 0U, stream,
            work, pair_choices, target, match_count, matches);
        break;
    case KernelVariant::row_major_wg128_launch_bounds:
        hipLaunchKernelGGL(
            row_major_wg128_launch_bounds_kernel, dim3(blocks), dim3(128U),
            0U, stream, work, pair_choices, target, match_count, matches);
        break;
    case KernelVariant::plane_major_wg64:
        hipLaunchKernelGGL(
            plane_major_kernel, dim3(blocks), dim3(64U),
            kKeyPlaneCount * 64U * kWordBytes, stream,
            work, pair_choices, target, match_count, matches);
        break;
    case KernelVariant::plane_major_wg128:
        hipLaunchKernelGGL(
            plane_major_kernel, dim3(blocks), dim3(128U),
            kKeyPlaneCount * 128U * kWordBytes, stream,
            work, pair_choices, target, match_count, matches);
        break;
    case KernelVariant::plane_major_wg256:
        hipLaunchKernelGGL(
            plane_major_kernel, dim3(blocks), dim3(256U),
            kKeyPlaneCount * 256U * kWordBytes, stream,
            work, pair_choices, target, match_count, matches);
        break;
    case KernelVariant::plane_major_fixed_wg128_launch_bounds:
        hipLaunchKernelGGL(
            fixed_plane_major_wg128_kernel,
            dim3(blocks), dim3(128U), 0U, stream, work, pair_choices, target,
            match_count, matches);
        break;
    }
}

}  // namespace keysearcher::hip_provider
