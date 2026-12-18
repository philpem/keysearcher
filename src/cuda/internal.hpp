/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Private interfaces shared by the CUDA scheduler, launch code, backend and
 * diagnostic program. Device implementation details remain in the .cu/.cuh
 * files; this header describes only host-visible work and result records.
 */
#pragma once

#include "../gpu/fibre_schedule.hpp"

#include <keysearcher/cuda_backend.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace keysearcher::cuda {

using Target = std::array<std::uint8_t, 8>;

inline constexpr Target kHistoricalTarget = {
    0xA0, 0x86, 0x0C, 0x28, 0x4E, 0x94, 0xB9, 0xB6,
};

using gpu::FibreDomain;
using gpu::FibreMatch;
using gpu::FibreWork;
using gpu::FibreWorkSource;
using gpu::kFibreMatchCapacity;

enum class FibreKernel {
    scalar,
    word_bitsliced,
};

enum class SearchOutput {
    // Library users receive results only; the diagnostic CLI also prints
    // throughput and matches for an operator running it interactively.
    quiet,
    progress,
};

using gpu::build_fibre_domain;
using gpu::canonical_group_number;
using gpu::full_byte_positions;

void select_device(unsigned device_index);
void initialize_cuda_context(unsigned device_index);

SearchResult search_fibres(
    const FibreDomain& domain, std::uint64_t first_group,
    std::uint64_t group_count, std::uint64_t limit, const Target& target,
    const char* label, FibreKernel kernel, SearchOutput output,
    const CandidateCallback* candidate_callback = nullptr,
    const ProgressCallback* progress_callback = nullptr,
    const BatchCallback* batch_callback = nullptr);

void transform_key(const std::uint8_t key[7], std::uint8_t output[8]);
int search_counter(std::uint64_t start, std::uint64_t count,
                   const Target& target);

struct KeyChunkMatch {
    bool found = false;
    std::uint64_t index = 0;
    std::uint8_t key[7] = {0, 0, 0, 0, 0, 0, 0};
};

KeyChunkMatch search_key_chunk(const std::uint8_t* host_keys,
                               std::size_t count, std::uint64_t base,
                               const Target& target);

int validate_scalar_fibres(std::uint64_t start, std::uint64_t count);
int validate_bitsliced_fibres(std::uint64_t count);

}  // namespace keysearcher::cuda
