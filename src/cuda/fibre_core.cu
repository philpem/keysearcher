/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Production CUDA fibre search. A preparation kernel computes the CMD05
 * round-23 output shared by a bounded fibre segment. The main kernel then
 * transposes up to 32 keys per CUDA thread and evaluates rounds 22 through 0
 * with word-bitsliced nonlinear-function state.
 */
#include "internal.hpp"
#include "bitslice_device.cuh"
#include "scalar_core.cuh"
#include "fibre_device.cuh"

#include <keysearcher/cmd05.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <limits>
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

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer(std::size_t count, const char* operation)
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error(std::string(operation) +
                                    ": allocation size overflow");
        }
        void* allocation = nullptr;
        check_cuda(cudaMalloc(&allocation, count * sizeof(T)), operation);
        pointer_ = static_cast<T*>(allocation);
    }

    ~DeviceBuffer()
    {
        if (pointer_ != nullptr) {
            /* Cleanup must not hide the original CUDA failure while unwinding.
             * A later backend reconstruction creates fresh provider state. */
            (void)cudaFree(pointer_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const noexcept { return pointer_; }

private:
    T* pointer_ = nullptr;
};

template <typename T>
class PinnedHostBuffer {
public:
    PinnedHostBuffer(std::size_t count, const char* operation)
    {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error(std::string(operation) +
                                    ": allocation size overflow");
        }
        void* allocation = nullptr;
        check_cuda(cudaHostAlloc(&allocation, count * sizeof(T),
                                 cudaHostAllocDefault),
                   operation);
        pointer_ = static_cast<T*>(allocation);
    }

    ~PinnedHostBuffer()
    {
        if (pointer_ != nullptr) {
            (void)cudaFreeHost(pointer_);
        }
    }

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    T* get() const noexcept { return pointer_; }

private:
    T* pointer_ = nullptr;
};

class CudaStream {
public:
    explicit CudaStream(const char* operation)
    {
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                   operation);
    }

    ~CudaStream()
    {
        if (stream_ != nullptr) {
            /* Drain any in-flight work before sibling device/pinned buffers
             * are freed during stack unwinding. */
            (void)cudaStreamSynchronize(stream_);
            (void)cudaStreamDestroy(stream_);
        }
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    cudaStream_t get() const noexcept { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

void upload_target(const Target& target)
{
    check_cuda(cudaMemcpyToSymbol(expected, target.data(), target.size()),
               "copy CUDA fibre target");
}

void print_key(const std::uint8_t key[7])
{
    for (int index = 0; index < 7; ++index) {
        std::printf("%02X ", key[index]);
    }
    std::putchar('"');
    for (int index = 0; index < 7; ++index) {
        std::putchar(std::isprint(key[index]) ? key[index] : '.');
    }
    std::putchar('"');
}

__device__ __forceinline__ void record_fibre_match(
        uint64_t group, uint32_t candidate, const uint8_t key[7],
        uint64_t *match_count, FibreMatch *matches)
{
    unsigned long long slot = atomicAdd(
        reinterpret_cast<unsigned long long *>(match_count), 1ULL);
    if (slot >= kFibreMatchCapacity)
        return;
    matches[slot].group = group;
    matches[slot].candidate = candidate;
#pragma unroll
    for (unsigned byte = 0; byte < 7; byte++)
        matches[slot].key[byte] = key[byte];
}

/* Compute h23 with all GPU lanes occupied.  A record is deliberately much
 * smaller than its fibre, so repeating this preparation costs less than one
 * tenth of one percent of the remaining per-candidate NLF work while keeping
 * search blocks bounded and load-balanced. */
__global__ __launch_bounds__(256, 4)
void fibre_prepare_kernel(FibreWork *work, uint64_t work_count,
                          const uint16_t *pair_choices)
{
    __shared__ uint8_t sbox[6 * 64];
    for (int i = threadIdx.x; i < 6 * 64; i += blockDim.x)
        sbox[i] = sbox_bit(i / 64, i % 64);
    __syncthreads();

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= work_count)
        return;

    FibreWork item = work[tid];
    uint8_t key[7];
    unpack_pair(pair_choices[item.pair_offset[0]], &key[0], &key[6]);
    unpack_pair(pair_choices[item.pair_offset[1]], &key[1], &key[5]);
    unpack_pair(pair_choices[item.pair_offset[2]], &key[2], &key[4]);
    key[3] = item.middle_byte;
    work[tid].first_round_output = first_round_output(key, sbox);
}

struct Round7Survivor {
    std::uint32_t work_index;
    std::uint32_t local_candidate;
    std::uint8_t data[8];
};

static_assert(sizeof(Round7Survivor) == 16, "unexpected Round7Survivor layout");

constexpr std::uint64_t kRound7SurvivorCapacity = 262144ULL;

/* One block consumes the same bounded fibre record as the scalar kernel.
 * Each of its 128 threads owns up to 32 consecutive candidates. Stopping after
 * round 7 avoids 98.2% warp-level divergence in round 6; surviving candidates
 * (~1/256) are handed to fibre_verify_round7_survivors_kernel(). */
__global__ __launch_bounds__(128, 2)
void fibre_bitslice_round7_kernel(
        const FibreWork * __restrict__ work,
        const uint16_t * __restrict__ pair_choices,
        uint64_t * __restrict__ survivor_count,
        Round7Survivor * __restrict__ survivors)
{
    __shared__ FibreWork item;
    __shared__ uint32_t key_planes[128][56];

    if (threadIdx.x == 0)
        item = work[blockIdx.x];
    __syncthreads();

    uint32_t first_local = threadIdx.x * 32;
    if (first_local >= item.candidate_count)
        return;

    uint32_t data[8][8];
    uint32_t active = CudaBitsliceCore::bitslice_load_fibre_group(
        item, pair_choices, first_local, key_planes[threadIdx.x], data);
    active = CudaBitsliceCore::bitslice_run_through_round7(
        key_planes[threadIdx.x], data, active, round_key, round_mode,
        expected[7]);
    if (active == 0)
        return;

    const unsigned count = static_cast<unsigned>(__popc(active));
    const unsigned long long base = atomicAdd(
        reinterpret_cast<unsigned long long *>(survivor_count),
        static_cast<unsigned long long>(count));
    unsigned offset = 0;
    while (active != 0) {
        const unsigned lane = static_cast<unsigned>(__ffs(active) - 1);
        const unsigned long long slot = base + offset;
        if (slot < kRound7SurvivorCapacity) {
            Round7Survivor entry;
            entry.work_index = blockIdx.x;
            entry.local_candidate = first_local + lane;
#pragma unroll
            for (unsigned byte = 0; byte < 8; byte++) {
                uint8_t value = 0;
#pragma unroll
                for (unsigned bit = 0; bit < 8; bit++) {
                    value |= static_cast<uint8_t>(
                        ((data[byte][bit] >> lane) & 1u) << bit);
                }
                entry.data[byte] = value;
            }
            survivors[slot] = entry;
        }
        active &= active - 1;
        ++offset;
    }
}

/* Complete rounds 6 through 0 for candidates that passed the round-7 byte
 * filter. Only ~1/256 of candidates reach this kernel, so scalar evaluation
 * runs at full lane utilization and takes <0.1% of batch time. */
__global__ __launch_bounds__(256, 4)
void fibre_verify_round7_survivors_kernel(
        const FibreWork * __restrict__ work,
        const uint16_t * __restrict__ pair_choices,
        const uint64_t * __restrict__ survivor_count,
        const Round7Survivor * __restrict__ survivors,
        uint64_t * __restrict__ match,
        FibreMatch * __restrict__ matches)
{
    __shared__ uint8_t sbox[6 * 64];
    for (int i = threadIdx.x; i < 6 * 64; i += blockDim.x)
        sbox[i] = sbox_bit(i / 64, i % 64);
    __syncthreads();

    uint64_t total = *survivor_count;
    if (total > kRound7SurvivorCapacity)
        return;

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += stride) {
        const Round7Survivor entry = survivors[idx];
        const FibreWork item = work[entry.work_index];
        uint8_t key[7];
        CudaBitsliceCore::bitslice_unpack_fibre_key(
            item, pair_choices, entry.local_candidate, key);
        uint8_t d[8];
#pragma unroll
        for (unsigned byte = 0; byte < 8; byte++)
            d[byte] = entry.data[byte];

        bool matched = true;
        for (int round = 6; round >= 0; round--) {
            if (cmd05_round(key, d, round, sbox) != expected[round]) {
                matched = false;
                break;
            }
        }
        if (matched) {
            record_fibre_match(item.group,
                item.first_candidate + entry.local_candidate, key,
                match, matches);
        }
    }
}

/* Fallback inline full-round bitsliced kernel used only if an adversarial
 * target overflows the round-7 survivor buffer. */
__global__ __launch_bounds__(128, 2)
void fibre_bitslice_search_kernel(
        const FibreWork *work, const uint16_t *pair_choices, uint64_t *match,
        FibreMatch *matches)
{
    __shared__ FibreWork item;
    __shared__ uint32_t key_planes[128][56];

    if (threadIdx.x == 0)
        item = work[blockIdx.x];
    __syncthreads();

    uint32_t first_local = threadIdx.x * 32;
    if (first_local >= item.candidate_count)
        return;

    uint32_t data[8][8];
    uint32_t active = CudaBitsliceCore::bitslice_load_fibre_group(
        item, pair_choices, first_local, key_planes[threadIdx.x], data);
    active = CudaBitsliceCore::bitslice_finish_after_first_round(
        key_planes[threadIdx.x], data, active, true,
        round_key, round_mode, expected);
    if (active == 0)
        return;

    while (active != 0) {
        unsigned lane = __ffs(active) - 1;
        uint8_t key[7];
#pragma unroll
        for (unsigned byte = 0; byte < 7; byte++) {
            uint8_t value = 0;
#pragma unroll
            for (unsigned bit = 0; bit < 8; bit++) {
                value |= static_cast<uint8_t>(
                    ((key_planes[threadIdx.x][byte * 8 + bit] >> lane) & 1u)
                    << bit);
            }
            key[byte] = value;
        }
        record_fibre_match(item.group,
            item.first_candidate + first_local + lane, key, match, matches);
        active &= active - 1;
    }
}


/* Each block owns one bounded fibre segment.  Threads enumerate independent
 * ordered byte-pair choices, but all begin at round 22 using the h23 byte
 * produced by fibre_prepare_kernel(). */
__global__ __launch_bounds__(256, 4)
void fibre_search_kernel(const FibreWork *work, const uint16_t *pair_choices,
                         uint64_t *match, FibreMatch *matches)
{
    __shared__ uint8_t sbox[6 * 64];
    __shared__ FibreWork item;

    for (int i = threadIdx.x; i < 6 * 64; i += blockDim.x)
        sbox[i] = sbox_bit(i / 64, i % 64);
    if (threadIdx.x == 0)
        item = work[blockIdx.x];
    __syncthreads();

    for (uint32_t local = threadIdx.x; local < item.candidate_count;
         local += blockDim.x) {
        uint32_t ordinal = item.first_candidate + local;
        uint32_t pair_index0 = ordinal % item.pair_count[0];
        ordinal /= item.pair_count[0];
        uint32_t pair_index1 = ordinal % item.pair_count[1];
        ordinal /= item.pair_count[1];
        uint32_t pair_index2 = ordinal;

        uint8_t key[7];
        unpack_pair(pair_choices[item.pair_offset[0] + pair_index0],
                    &key[0], &key[6]);
        unpack_pair(pair_choices[item.pair_offset[1] + pair_index1],
                    &key[1], &key[5]);
        unpack_pair(pair_choices[item.pair_offset[2] + pair_index2],
                    &key[2], &key[4]);
        key[3] = item.middle_byte;

        if (cmd05_after_first_round<true>(key, item.first_round_output,
                                           NULL, sbox)) {
            record_fibre_match(item.group, item.first_candidate + local, key,
                               match, matches);
        }
    }
}


std::size_t choose_launch_block_count(FibreKernel kernel,
                                      std::size_t work_capacity)
{
    int device = 0;
    int sm_count = 0;
    int active_blocks_per_sm = 0;
    const int threads = kernel == FibreKernel::word_bitsliced ? 128 : 256;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(
            &sm_count, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        sm_count <= 0) {
        return 1024U;
    }
    const cudaError_t occupancy_status =
        kernel == FibreKernel::word_bitsliced
            ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &active_blocks_per_sm, fibre_bitslice_round7_kernel,
                  threads, 0)
            : cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &active_blocks_per_sm, fibre_search_kernel, threads, 0);
    if (occupancy_status != cudaSuccess || active_blocks_per_sm <= 0) {
        return 1024U;
    }

    const std::size_t wave_blocks =
        static_cast<std::size_t>(sm_count) *
        static_cast<std::size_t>(active_blocks_per_sm);
    /* Launch at least 32 full GPU waves (and at least ~1,024 blocks) so
     * every batch finishes on an exact wave boundary without idling SMs on
     * a partial tail wave, while keeping per-batch latency bounded for
     * duty-cycle and progress callbacks. */
    const std::size_t minimum_blocks =
        std::max<std::size_t>(1024U, wave_blocks * 32U);
    const std::size_t rounded_blocks =
        ((minimum_blocks + wave_blocks - 1U) / wave_blocks) * wave_blocks;
    if (rounded_blocks <= work_capacity) {
        return rounded_blocks;
    }
    const std::size_t capped_blocks = (work_capacity / wave_blocks) * wave_blocks;
    return capped_blocks != 0U ? capped_blocks : work_capacity;
}

struct PreparedBatch {
    std::size_t slot = 0;
    std::size_t count = 0;
    std::uint64_t candidates = 0;
    std::uint64_t completed_groups = 0;
    bool use_gpu_prepare = false;
};

class HostBatchPreparer {
public:
    HostBatchPreparer(const FibreDomain& domain, FibreWorkSource& source,
                      std::size_t work_capacity,
                      std::uint64_t candidates_per_launch,
                      std::uint64_t limit)
        : domain_(domain),
          source_(source),
          work_capacity_(work_capacity),
          candidates_per_launch_(candidates_per_launch),
          limit_(limit)
    {
    }

    PreparedBatch next(std::size_t slot, FibreWork* destination)
    {
        /* Host preparation runs while the GPU executes the preceding batch.
         * Computing up to 64 unique round-23 outputs on the CPU (~30 ms) stays
         * well inside a typical GPU batch and avoids launching the serial
         * GPU preparation kernel for all interior and medium-sized fibres. */
        constexpr std::size_t kMaxHostPrepareGroups = 64U;
        PreparedBatch batch{};
        batch.slot = slot;
        if (limit_ != 0 && scheduled_candidates_ >= limit_) {
            return batch;
        }
        std::size_t host_prepare_groups = 0;
        while (batch.count < work_capacity_ &&
               batch.candidates < candidates_per_launch_ &&
               (limit_ == 0 ||
                scheduled_candidates_ + batch.candidates < limit_)) {
            const std::uint64_t remaining_launch =
                candidates_per_launch_ - batch.candidates;
            const std::uint64_t remaining_limit = limit_ == 0
                ? remaining_launch
                : limit_ - scheduled_candidates_ - batch.candidates;
            const auto maximum = static_cast<std::uint32_t>(
                std::min(remaining_launch, remaining_limit));
            FibreWork item{};
            if (!source_.next(&item, maximum)) {
                break;
            }
            if (!batch.use_gpu_prepare) {
                if (has_cached_h23_ && item.group == cached_h23_group_) {
                    item.first_round_output = cached_h23_value_;
                } else if (host_prepare_groups < kMaxHostPrepareGroups) {
                    cmd05::Key representative{};
                    const std::uint16_t p0 =
                        domain_.pair_choices[item.pair_offset[0]];
                    const std::uint16_t p1 =
                        domain_.pair_choices[item.pair_offset[1]];
                    const std::uint16_t p2 =
                        domain_.pair_choices[item.pair_offset[2]];
                    representative[0] = static_cast<std::uint8_t>(p0);
                    representative[6] = static_cast<std::uint8_t>(p0 >> 8U);
                    representative[1] = static_cast<std::uint8_t>(p1);
                    representative[5] = static_cast<std::uint8_t>(p1 >> 8U);
                    representative[2] = static_cast<std::uint8_t>(p2);
                    representative[4] = static_cast<std::uint8_t>(p2 >> 8U);
                    representative[3] = item.middle_byte;
                    cached_h23_value_ = cmd05::first_round_output(representative);
                    cached_h23_group_ = item.group;
                    has_cached_h23_ = true;
                    item.first_round_output = cached_h23_value_;
                    ++host_prepare_groups;
                } else {
                    batch.use_gpu_prepare = true;
                }
            }
            batch.candidates += item.candidate_count;
            destination[batch.count++] = item;
        }
        scheduled_candidates_ += batch.candidates;
        batch.completed_groups = source_.completed_groups();
        return batch;
    }

private:
    const FibreDomain& domain_;
    FibreWorkSource& source_;
    std::size_t work_capacity_;
    std::uint64_t candidates_per_launch_;
    std::uint64_t limit_;
    std::uint64_t scheduled_candidates_ = 0;
    bool has_cached_h23_ = false;
    std::uint64_t cached_h23_group_ = 0;
    std::uint8_t cached_h23_value_ = 0;
};

}  // namespace

SearchResult search_fibres(
    const FibreDomain& domain, std::uint64_t first_group,
    std::uint64_t group_count, std::uint64_t limit, const Target& target,
    const char* label, FibreKernel kernel, SearchOutput output,
    const CandidateCallback* candidate_callback,
    const ProgressCallback* progress_callback,
    const BatchCallback* batch_callback)
{
    constexpr std::size_t kWorkCapacity = 8192;
    constexpr std::uint64_t kCandidatesPerWork = 4096;
    const std::size_t launch_blocks =
        choose_launch_block_count(kernel, kWorkCapacity);
    const std::uint64_t candidates_per_launch =
        static_cast<std::uint64_t>(launch_blocks) * kCandidatesPerWork;
    PinnedHostBuffer<FibreWork> host_work_buffers[2] = {
        PinnedHostBuffer<FibreWork>(
            kWorkCapacity, "allocate pinned CUDA fibre work buffer 0"),
        PinnedHostBuffer<FibreWork>(
            kWorkCapacity, "allocate pinned CUDA fibre work buffer 1"),
    };
    PinnedHostBuffer<std::uint64_t> host_counters(
        2U, "allocate pinned CUDA fibre counters");
    FibreWorkSource source(domain, first_group, group_count);

    DeviceBuffer<FibreWork> device_work(kWorkCapacity,
                                        "allocate CUDA fibre work");
    DeviceBuffer<std::uint16_t> device_pair_choices(
        domain.pair_choices.size(), "allocate CUDA fibre pair choices");
    DeviceBuffer<std::uint64_t> device_counters(
        2U, "allocate CUDA fibre counters");
    DeviceBuffer<FibreMatch> device_matches(
        kFibreMatchCapacity, "allocate CUDA fibre matches");
    DeviceBuffer<Round7Survivor> device_survivors(
        kernel == FibreKernel::word_bitsliced ? kRound7SurvivorCapacity : 1U,
        "allocate CUDA round-7 survivors");
    /* Declared last so ~CudaStream drains in-flight work before any device or
     * pinned host buffer is freed on error or callback exception. */
    CudaStream stream("create CUDA fibre stream");
    std::vector<FibreMatch> host_matches(kFibreMatchCapacity);

    upload_target(target);
    check_cuda(cudaMemcpyAsync(
                   device_pair_choices.get(), domain.pair_choices.data(),
                   domain.pair_choices.size() * sizeof(std::uint16_t),
                   cudaMemcpyHostToDevice, stream.get()),
               "copy CUDA fibre pair choices");
    check_cuda(cudaStreamSynchronize(stream.get()),
               "synchronize CUDA fibre pair choices");

    if (output == SearchOutput::progress && limit != 0) {
        std::printf("%s: %llu groups, at most %llu candidates\n", label,
                    static_cast<unsigned long long>(group_count),
                    static_cast<unsigned long long>(limit));
    } else if (output == SearchOutput::progress && first_group == 0 &&
               group_count == domain.group_count) {
        std::printf("%s: %llu groups, %llu candidates\n", label,
                    static_cast<unsigned long long>(group_count),
                    static_cast<unsigned long long>(domain.candidate_count));
    } else if (output == SearchOutput::progress) {
        std::printf("%s: %llu groups, all candidates in range\n", label,
                    static_cast<unsigned long long>(group_count));
    }

    std::uint64_t tested = 0;
    std::uint64_t total_matches = 0;
    std::uint64_t reported_groups = 0;
    HostBatchPreparer preparer(
        domain, source, kWorkCapacity, candidates_per_launch, limit);

    const auto start_time = std::chrono::steady_clock::now();
    PreparedBatch current = preparer.next(0U, host_work_buffers[0].get());
    while (current.count != 0U) {
        check_cuda(cudaMemcpyAsync(
                       device_work.get(), host_work_buffers[current.slot].get(),
                       current.count * sizeof(FibreWork),
                       cudaMemcpyHostToDevice, stream.get()),
                   "copy CUDA fibre work");
        check_cuda(cudaMemsetAsync(device_counters.get(), 0,
                                   2U * sizeof(std::uint64_t), stream.get()),
                   "clear CUDA fibre counters");

        if (current.use_gpu_prepare) {
            constexpr int kPrepareThreads = 256;
            const std::uint64_t prepare_blocks =
                (current.count + kPrepareThreads - 1U) / kPrepareThreads;
            fibre_prepare_kernel<<<static_cast<unsigned>(prepare_blocks),
                                   kPrepareThreads, 0, stream.get()>>>(
                device_work.get(), current.count, device_pair_choices.get());
            check_cuda(cudaGetLastError(), "launch CUDA fibre preparation");
        }
        if (kernel == FibreKernel::word_bitsliced) {
            fibre_bitslice_round7_kernel<<<
                static_cast<unsigned>(current.count), 128, 0, stream.get()>>>(
                device_work.get(), device_pair_choices.get(),
                device_counters.get() + 1U, device_survivors.get());
            check_cuda(cudaGetLastError(),
                       "launch bitsliced CUDA round-7 fibre search");
            constexpr unsigned kVerifyBlocks = 128U;
            constexpr int kVerifyThreads = 256;
            fibre_verify_round7_survivors_kernel<<<
                kVerifyBlocks, kVerifyThreads, 0, stream.get()>>>(
                device_work.get(), device_pair_choices.get(),
                device_counters.get() + 1U, device_survivors.get(),
                device_counters.get(), device_matches.get());
            check_cuda(cudaGetLastError(),
                       "launch CUDA round-7 survivor verification");
        } else {
            fibre_search_kernel<<<
                static_cast<unsigned>(current.count), 256, 0, stream.get()>>>(
                device_work.get(), device_pair_choices.get(),
                device_counters.get(), device_matches.get());
            check_cuda(cudaGetLastError(), "launch scalar CUDA fibre search");
        }
        check_cuda(cudaMemcpyAsync(
                       host_counters.get(), device_counters.get(),
                       2U * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                       stream.get()),
                   "copy CUDA fibre counters");

        /* Prepare the next batch on the host while the GPU executes the
         * current batch. GPU execution of the next batch still waits until
         * after batch_callback returns so duty-cycle pacing stays exact. */
        const std::size_t next_slot = current.slot ^ 1U;
        PreparedBatch next =
            preparer.next(next_slot, host_work_buffers[next_slot].get());

        check_cuda(cudaStreamSynchronize(stream.get()),
                   "synchronize CUDA fibre search");

        if (kernel == FibreKernel::word_bitsliced &&
            host_counters.get()[1] > kRound7SurvivorCapacity) {
            check_cuda(cudaMemsetAsync(device_counters.get(), 0,
                                       sizeof(std::uint64_t), stream.get()),
                       "clear CUDA fallback match count");
            fibre_bitslice_search_kernel<<<
                static_cast<unsigned>(current.count), 128, 0, stream.get()>>>(
                device_work.get(), device_pair_choices.get(),
                device_counters.get(), device_matches.get());
            check_cuda(cudaGetLastError(),
                       "launch fallback bitsliced CUDA fibre search");
            check_cuda(cudaMemcpyAsync(
                           host_counters.get(), device_counters.get(),
                           sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                           stream.get()),
                       "copy CUDA fallback match count");
            check_cuda(cudaStreamSynchronize(stream.get()),
                       "synchronize fallback CUDA fibre search");
        }

        tested += current.candidates;
        const std::uint64_t launch_matches = host_counters.get()[0];
        if (launch_matches > kFibreMatchCapacity) {
            throw std::runtime_error(
                "CUDA match buffer exhausted; no candidate result is complete");
        }
        if (launch_matches != 0) {
            check_cuda(cudaMemcpyAsync(
                           host_matches.data(), device_matches.get(),
                           launch_matches * sizeof(FibreMatch),
                           cudaMemcpyDeviceToHost, stream.get()),
                       "copy CUDA fibre matches");
            check_cuda(cudaStreamSynchronize(stream.get()),
                       "synchronize CUDA fibre matches");
            for (std::uint64_t index = 0; index < launch_matches; ++index) {
                const FibreMatch& found = host_matches[index];
                if (output == SearchOutput::progress) {
                    std::printf("MATCH at group %llu, candidate %u: ",
                                static_cast<unsigned long long>(found.group),
                                found.candidate);
                    print_key(found.key);
                    std::printf("\n");
                }
                if (candidate_callback != nullptr && *candidate_callback) {
                    cmd05::Key key{};
                    std::copy(found.key, found.key + key.size(), key.begin());
                    if (!cmd05::verifies(key, target)) {
                        throw std::runtime_error(
                            "CUDA backend disagrees with reference verifier");
                    }
                    (*candidate_callback)(key);
                }
            }
            total_matches += launch_matches;
        }
        if (current.completed_groups > reported_groups &&
            progress_callback != nullptr && *progress_callback) {
            (*progress_callback)(current.completed_groups);
            reported_groups = current.completed_groups;
        }
        if (batch_callback != nullptr && *batch_callback) {
            (*batch_callback)();
        }

        if (output == SearchOutput::progress) {
            const double seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start_time).count();
            std::fprintf(stderr, "\rtested %llu, %.0f candidates/s",
                         static_cast<unsigned long long>(tested),
                         seconds > 0.0 ? tested / seconds : 0.0);
        }
        current = next;
    }
    if (output == SearchOutput::progress) {
        std::fprintf(stderr, "\n");
    }

    if (output == SearchOutput::progress) {
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start_time).count();
        std::printf("%s: %llu tested in %.3f s (%.0f candidates/s)\n", label,
                    static_cast<unsigned long long>(tested), seconds,
                    seconds > 0.0 ? tested / seconds : 0.0);
        if (total_matches == 0) {
            std::printf("no match\n");
        }
    }

    return {tested, total_matches};
}

}  // namespace keysearcher::cuda
