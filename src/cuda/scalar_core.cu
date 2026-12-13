/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Scalar CUDA kernels used by transform diagnostics, counter searches and
 * caller-supplied key lists. Production fibre searching is implemented in
 * fibre_core.cu; these kernels remain an independent regression path.
 */
#include "internal.hpp"
#include "scalar_core.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace keysearcher::cuda {
namespace {

void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

void upload_target(const Target& target)
{
    check_cuda(cudaMemcpyToSymbol(expected, target.data(), target.size()),
               "copy scalar CUDA target");
}

__global__ void test_kernel(const uint8_t *key, uint8_t *out)
{
    __shared__ uint8_t sbox[6 * 64];
    for (int i = threadIdx.x; i < 6 * 64; i += blockDim.x)
        sbox[i] = sbox_bit(i / 64, i % 64);
    __syncthreads();

    uint8_t k[7];
    for (int i = 0; i < 7; i++)
        k[i] = key[i];
    cmd05_decrypt(k, out, sbox);
}

__global__ __launch_bounds__(256, 4)
void batch_kernel(uint64_t start, uint64_t n, uint64_t *match,
                  uint64_t *tested)
{
    __shared__ uint8_t sbox[6 * 64];
    for (int i = threadIdx.x; i < 6 * 64; i += blockDim.x)
        sbox[i] = sbox_bit(i / 64, i % 64);
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n)
        return;

    uint64_t v = start + tid;
    uint8_t k[7];
    for (int i = 0; i < 7; i++) {
        k[i] = (uint8_t)(v & 0xFF);
        v >>= 8;
    }

    if (cmd05_matches_expected(k, sbox)) {
        unsigned long long slot =
            atomicAdd((unsigned long long *)match, 1ULL);
        if (slot == 0)
            tested[0] = start + tid;
    }
}

/* Search a caller-supplied list of candidate keys.  Each record is eight
 * bytes so the buffer stays naturally aligned; only the first seven bytes
 * are key material.  The kernel records the first match's index and key.
 * Three resident blocks allow ptxas to use enough registers to keep the
 * candidate state off the local stack; the counter kernel is faster with
 * four blocks and its lower register limit. */
__global__ __launch_bounds__(256, 3)
void keys_kernel(const uint8_t *keys, uint64_t n, uint64_t base,
                 uint64_t *match, uint64_t *found_index,
                 uint8_t *found_key)
{
    __shared__ uint8_t sbox[6 * 64];
    for (int i = threadIdx.x; i < 6 * 64; i += blockDim.x)
        sbox[i] = sbox_bit(i / 64, i % 64);
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n)
        return;

    const uint8_t *record = keys + tid * 8;
    uint8_t k[7];
    for (int i = 0; i < 7; i++)
        k[i] = record[i];

    if (cmd05_matches_expected(k, sbox)) {
        unsigned long long slot =
            atomicAdd((unsigned long long *)match, 1ULL);
        if (slot == 0) {
            *found_index = base + tid;
            for (int i = 0; i < 7; i++)
                found_key[i] = k[i];
        }
    }
}


}  // namespace

void transform_key(const std::uint8_t key[7], std::uint8_t output[8])
{
    std::uint8_t* device_key = nullptr;
    std::uint8_t* device_output = nullptr;
    check_cuda(cudaMalloc(&device_key, 7), "allocate CUDA diagnostic key");
    check_cuda(cudaMalloc(&device_output, 8), "allocate CUDA diagnostic output");
    check_cuda(cudaMemcpy(device_key, key, 7, cudaMemcpyHostToDevice),
               "copy CUDA diagnostic key");
    test_kernel<<<1, 1>>>(device_key, device_output);
    check_cuda(cudaGetLastError(), "launch CUDA transform kernel");
    check_cuda(cudaDeviceSynchronize(), "synchronize CUDA transform kernel");
    check_cuda(cudaMemcpy(output, device_output, 8, cudaMemcpyDeviceToHost),
               "copy CUDA transform output");
    cudaFree(device_key);
    cudaFree(device_output);
}

int search_counter(std::uint64_t start, std::uint64_t count,
                   const Target& target)
{
    upload_target(target);
    std::uint64_t* device_match = nullptr;
    std::uint64_t* device_found = nullptr;
    check_cuda(cudaMalloc(&device_match, sizeof(std::uint64_t)),
               "allocate CUDA counter match");
    check_cuda(cudaMalloc(&device_found, sizeof(std::uint64_t)),
               "allocate CUDA counter result");
    check_cuda(cudaMemset(device_match, 0, sizeof(std::uint64_t)),
               "clear CUDA counter match");
    check_cuda(cudaMemset(device_found, 0, sizeof(std::uint64_t)),
               "clear CUDA counter result");

    constexpr int threads = 256;
    const std::uint64_t blocks = (count + threads - 1U) / threads;
    std::printf("candidates: %llu, blocks: %llu, threads: %d\n",
                static_cast<unsigned long long>(count),
                static_cast<unsigned long long>(blocks), threads);
    const auto begin = std::chrono::steady_clock::now();
    batch_kernel<<<static_cast<unsigned>(blocks), threads>>>(
        start, count, device_match, device_found);
    check_cuda(cudaGetLastError(), "launch CUDA counter kernel");
    check_cuda(cudaDeviceSynchronize(), "synchronize CUDA counter kernel");
    const double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();

    std::uint64_t matches = 0;
    std::uint64_t found = 0;
    check_cuda(cudaMemcpy(&matches, device_match, sizeof(matches),
                          cudaMemcpyDeviceToHost), "copy CUDA counter match");
    check_cuda(cudaMemcpy(&found, device_found, sizeof(found),
                          cudaMemcpyDeviceToHost), "copy CUDA counter result");
    std::printf("time: %.3f s, rate: %.0f candidates/s\n", seconds,
                seconds > 0.0 ? count / seconds : 0.0);
    if (matches != 0) {
        std::printf("MATCH at counter %llu (0x%llx)\n",
                    static_cast<unsigned long long>(found),
                    static_cast<unsigned long long>(found));
    } else {
        std::printf("no match\n");
    }
    cudaFree(device_match);
    cudaFree(device_found);
    return matches != 0 ? 0 : 1;
}

KeyChunkMatch search_key_chunk(const std::uint8_t* host_keys,
                               std::size_t count, std::uint64_t base,
                               const Target& target)
{
    KeyChunkMatch result;
    if (count == 0) {
        return result;
    }
    upload_target(target);

    std::uint8_t* device_keys = nullptr;
    std::uint64_t* device_match = nullptr;
    std::uint64_t* device_index = nullptr;
    std::uint8_t* device_key = nullptr;
    check_cuda(cudaMalloc(&device_keys, count * 8), "allocate CUDA key list");
    check_cuda(cudaMalloc(&device_match, sizeof(std::uint64_t)),
               "allocate CUDA key-list match");
    check_cuda(cudaMalloc(&device_index, sizeof(std::uint64_t)),
               "allocate CUDA key-list index");
    check_cuda(cudaMalloc(&device_key, 7), "allocate CUDA matching key");
    check_cuda(cudaMemcpy(device_keys, host_keys, count * 8,
                          cudaMemcpyHostToDevice), "copy CUDA key list");
    check_cuda(cudaMemset(device_match, 0, sizeof(std::uint64_t)),
               "clear CUDA key-list match");
    check_cuda(cudaMemset(device_index, 0, sizeof(std::uint64_t)),
               "clear CUDA key-list index");

    constexpr int threads = 256;
    const std::uint64_t blocks = (count + threads - 1U) / threads;
    keys_kernel<<<static_cast<unsigned>(blocks), threads>>>(
        device_keys, count, base, device_match, device_index, device_key);
    check_cuda(cudaGetLastError(), "launch CUDA key-list kernel");
    check_cuda(cudaDeviceSynchronize(), "synchronize CUDA key-list kernel");

    std::uint64_t matches = 0;
    check_cuda(cudaMemcpy(&matches, device_match, sizeof(matches),
                          cudaMemcpyDeviceToHost), "copy CUDA key-list match");
    if (matches != 0) {
        result.found = true;
        check_cuda(cudaMemcpy(&result.index, device_index, sizeof(result.index),
                              cudaMemcpyDeviceToHost),
                   "copy CUDA matching index");
        check_cuda(cudaMemcpy(result.key, device_key, sizeof(result.key),
                              cudaMemcpyDeviceToHost),
                   "copy CUDA matching key");
    }
    cudaFree(device_keys);
    cudaFree(device_match);
    cudaFree(device_index);
    cudaFree(device_key);
    return result;
}

}  // namespace keysearcher::cuda
