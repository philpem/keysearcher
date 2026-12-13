/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA regression kernels compare the optimized fibre representation with the
 * complete scalar transform. They are deliberately separate from production
 * search code so expensive equivalence checks cannot enter the worker path.
 */
#include "internal.hpp"
#include "bitslice_device.cuh"
#include "scalar_core.cuh"
#include "fibre_device.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace keysearcher::cuda {
namespace {

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

__global__ void regression_prepare_kernel(
    FibreWork* work, std::uint64_t work_count,
    const std::uint16_t* pair_choices)
{
    __shared__ std::uint8_t sbox[6 * 64];
    for (int index = threadIdx.x; index < 6 * 64; index += blockDim.x) {
        sbox[index] = sbox_bit(index / 64, index % 64);
    }
    __syncthreads();

    const std::uint64_t index =
        static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= work_count) {
        return;
    }
    FibreWork item = work[index];
    std::uint8_t key[7];
    unpack_pair(pair_choices[item.pair_offset[0]], &key[0], &key[6]);
    unpack_pair(pair_choices[item.pair_offset[1]], &key[1], &key[5]);
    unpack_pair(pair_choices[item.pair_offset[2]], &key[2], &key[4]);
    key[3] = item.middle_byte;
    work[index].first_round_output = first_round_output(key, sbox);
}

/* Validation runs the complete scalar and bitsliced post-fibre transforms
 * for the same generated candidates and compares all eight output bytes.  It
 * is intentionally expensive and is used only by the explicit validation
 * command, not by searches. */
__global__ __launch_bounds__(128, 1)
void fibre_bitslice_validate_kernel(const FibreWork *work,
                                     const uint16_t *pair_choices,
                                     uint64_t *mismatches)
{
    __shared__ FibreWork item;
    __shared__ uint32_t key_planes[128][56];
    __shared__ uint8_t sbox[6 * 64];

    if (threadIdx.x == 0)
        item = work[blockIdx.x];
    for (unsigned index = threadIdx.x; index < sizeof(sbox);
         index += blockDim.x) {
        sbox[index] = sbox_bit(index / 64, index % 64);
    }
    __syncthreads();

    uint32_t first_local = threadIdx.x * 32;
    if (first_local >= item.candidate_count)
        return;

    uint32_t data[8][8];
    uint32_t valid = CudaBitsliceCore::bitslice_load_fibre_group(
        item, pair_choices, first_local, key_planes[threadIdx.x], data);
    CudaBitsliceCore::bitslice_finish_after_first_round(
        key_planes[threadIdx.x], data, valid, false,
        round_key, round_mode, expected);

    unsigned candidate_count = __popc(valid);
    for (unsigned lane = 0; lane < candidate_count; lane++) {
        uint8_t key[7];
        CudaBitsliceCore::bitslice_unpack_fibre_key(
            item, pair_choices, first_local + lane, key);

        uint8_t scalar_output[8];
        cmd05_after_first_round<false>(
            key, item.first_round_output, scalar_output, sbox);

        bool different = false;
#pragma unroll
        for (unsigned byte = 0; byte < 8; byte++) {
            uint8_t bitsliced_output = 0;
#pragma unroll
            for (unsigned bit = 0; bit < 8; bit++) {
                bitsliced_output |= static_cast<uint8_t>(
                    ((data[byte][bit] >> lane) & 1u) << bit);
            }
            different |= scalar_output[byte] != bitsliced_output;
        }
        if (different) {
            atomicAdd(reinterpret_cast<unsigned long long *>(mismatches),
                      1ULL);
        }
    }
}


/* Validation compares complete output blocks, not merely the almost-always
 * false target predicate.  The representative key preserves the four exact
 * integer pair sums and therefore must produce the same round-23 byte. */
__global__ void fibre_validate_kernel(uint64_t start, uint64_t count,
                                      uint64_t *mismatches)
{
    __shared__ uint8_t sbox[6 * 64];
    for (int i = threadIdx.x; i < 6 * 64; i += blockDim.x)
        sbox[i] = sbox_bit(i / 64, i % 64);
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count)
        return;

    uint64_t value = start + tid;
    uint8_t key[7];
    for (int i = 0; i < 7; i++) {
        key[i] = (uint8_t)value;
        value >>= 8;
    }

    uint8_t representative[7];
    for (int pair = 0; pair < 3; pair++) {
        unsigned sum = (unsigned)key[pair] + key[6 - pair];
        unsigned low = sum > 255 ? sum - 255 : 0;
        representative[pair] = (uint8_t)low;
        representative[6 - pair] = (uint8_t)(sum - low);
    }
    representative[3] = key[3];

    uint8_t full_output[8];
    uint8_t fibre_output[8];
    cmd05_transform<false>(key, full_output, sbox);
    uint8_t h23 = first_round_output(representative, sbox);
    cmd05_after_first_round<false>(key, h23, fibre_output, sbox);

    bool different = false;
    for (int i = 0; i < 8; i++)
        different |= full_output[i] != fibre_output[i];
    if (different)
        atomicAdd((unsigned long long *)mismatches, 1ULL);
}



}  // namespace

int validate_scalar_fibres(uint64_t start, uint64_t count)
{
    uint64_t *device_mismatches = NULL;
    check_cuda(cudaMalloc(&device_mismatches, sizeof(uint64_t)),
        "cudaMalloc fibre mismatches");
    check_cuda(cudaMemset(device_mismatches, 0, sizeof(uint64_t)),
        "clear fibre mismatches");

    const int threads = 256;
    uint64_t blocks = (count + threads - 1) / threads;
    fibre_validate_kernel<<<(unsigned)blocks, threads>>>(start, count,
                                                         device_mismatches);
    check_cuda(cudaGetLastError(), "fibre_validate_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync fibre validation");

    uint64_t mismatches = 0;
    check_cuda(cudaMemcpy(&mismatches, device_mismatches, sizeof(mismatches),
                   cudaMemcpyDeviceToHost), "copy fibre mismatches");
    cudaFree(device_mismatches);

    printf("fibre validation: start 0x%014llX, %llu candidates, "
           "%llu mismatches\n", (unsigned long long)start,
           (unsigned long long)count, (unsigned long long)mismatches);
    return mismatches == 0 ? 0 : 1;
}

int validate_bitsliced_fibres(uint64_t count)
{
    const uint64_t maximum_candidates = UINT64_C(1) << 22;
    if (count == 0 || count > maximum_candidates)
        throw std::runtime_error(
            "bitslice validation count must be between 1 and 4194304");

    FibreDomain domain = build_fibre_domain(full_byte_positions());
    std::vector<FibreWork> host_work;
    uint64_t generated = 0;
    constexpr unsigned sample_ranges = 8;
    for (unsigned sample = 0; sample < sample_ranges; sample++) {
        uint64_t sample_begin = generated;
        uint64_t sample_target = count / sample_ranges;
        if (sample < count % sample_ranges)
            sample_target++;

        /* Use evenly spaced interior points rather than adjacent groups so
         * validation covers different pair sums and middle bytes. */
        uint64_t first_group =
            (domain.group_count / (sample_ranges * 2)) * (sample * 2 + 1);
        FibreWorkSource source(
            domain, first_group, domain.group_count - first_group);
        while (generated - sample_begin < sample_target) {
            FibreWork item;
            uint64_t remaining =
                sample_target - (generated - sample_begin);
            if (!source.next(&item, static_cast<uint32_t>(remaining)))
                throw std::runtime_error(
                    "fibre domain ended during bitslice validation");
            generated += item.candidate_count;
            host_work.push_back(item);
        }
    }

    FibreWork *device_work = NULL;
    uint16_t *device_pair_choices = NULL;
    uint64_t *device_mismatches = NULL;
    check_cuda(cudaMalloc(&device_work, host_work.size() * sizeof(FibreWork)),
        "cudaMalloc bitslice validation work");
    check_cuda(cudaMalloc(&device_pair_choices,
                   domain.pair_choices.size() * sizeof(uint16_t)),
        "cudaMalloc bitslice validation pairs");
    check_cuda(cudaMalloc(&device_mismatches, sizeof(uint64_t)),
        "cudaMalloc bitslice validation mismatches");

    check_cuda(cudaMemcpy(device_work, host_work.data(),
                   host_work.size() * sizeof(FibreWork),
                   cudaMemcpyHostToDevice),
        "copy bitslice validation work");
    check_cuda(cudaMemcpy(device_pair_choices, domain.pair_choices.data(),
                   domain.pair_choices.size() * sizeof(uint16_t),
                   cudaMemcpyHostToDevice),
        "copy bitslice validation pairs");
    check_cuda(cudaMemset(device_mismatches, 0, sizeof(uint64_t)),
        "clear bitslice validation mismatches");

    const int prepare_threads = 256;
    uint64_t prepare_blocks =
        (host_work.size() + prepare_threads - 1) / prepare_threads;
    regression_prepare_kernel<<<(unsigned)prepare_blocks, prepare_threads>>>(
        device_work, host_work.size(), device_pair_choices);
    check_cuda(cudaGetLastError(), "bitslice validation prepare kernel");
    fibre_bitslice_validate_kernel<<<(unsigned)host_work.size(), 128>>>(
        device_work, device_pair_choices, device_mismatches);
    check_cuda(cudaGetLastError(), "fibre_bitslice_validate_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync bitslice fibre validation");

    uint64_t mismatches = 0;
    check_cuda(cudaMemcpy(&mismatches, device_mismatches, sizeof(mismatches),
                   cudaMemcpyDeviceToHost),
        "copy bitslice validation mismatches");
    cudaFree(device_work);
    cudaFree(device_pair_choices);
    cudaFree(device_mismatches);

    printf("bitslice fibre validation: %llu candidates, %llu mismatches\n",
           (unsigned long long)count, (unsigned long long)mismatches);
    return mismatches == 0 ? 0 : 1;
}

}  // namespace keysearcher::cuda
