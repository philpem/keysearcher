/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Private interfaces shared by the CUDA scheduler, launch code, backend and
 * diagnostic program. Device implementation details remain in the .cu/.cuh
 * files; this header describes only host-visible work and result records.
 */
#pragma once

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

struct FibreWork {
    std::uint64_t group;
    std::uint32_t first_candidate;
    std::uint32_t pair_offset[3];
    std::uint16_t pair_count[3];
    std::uint16_t candidate_count;
    std::uint8_t middle_byte;
    std::uint8_t first_round_output;
    std::uint8_t reserved[6];
};

static_assert(sizeof(FibreWork) == 40, "unexpected FibreWork layout");

struct FibreMatch {
    std::uint64_t group;
    std::uint32_t candidate;
    std::uint8_t key[7];
    std::uint8_t reserved[5];
};

static_assert(sizeof(FibreMatch) == 24, "unexpected FibreMatch layout");

inline constexpr std::uint64_t kFibreMatchCapacity = 4096;

struct PairSumChoices {
    std::uint16_t sum;
    std::uint16_t count;
    std::uint32_t offset;
};

struct FibreDomain {
    std::vector<std::uint16_t> pair_choices;
    std::vector<PairSumChoices> sums[3];
    std::vector<std::uint8_t> middle_bytes;
    std::uint64_t group_count = 0;
    std::uint64_t candidate_count = 0;
};

class FibreWorkSource {
public:
    FibreWorkSource(const FibreDomain& domain, std::uint64_t first_group,
                    std::uint64_t group_count);

    std::uint64_t completed_groups() const;
    bool next(FibreWork* work, std::uint32_t maximum_candidates);

private:
    static constexpr std::uint32_t kCandidatesPerWork = 4096;

    const FibreDomain& domain_;
    std::uint64_t first_group_;
    std::uint64_t group_;
    std::uint64_t end_group_;
    std::uint32_t offset_ = 0;
};

enum class FibreKernel {
    scalar,
    word_bitsliced,
};

FibreDomain build_fibre_domain(
    const std::vector<std::vector<std::uint8_t>>& positions);
std::vector<std::vector<std::uint8_t>> full_byte_positions();
std::uint64_t canonical_group_number(std::uint16_t sum0,
                                     std::uint16_t sum1,
                                     std::uint16_t sum2,
                                     std::uint8_t middle);

void select_device(unsigned device_index);
void initialize_cuda_context();

SearchResult search_fibres(
    const FibreDomain& domain, std::uint64_t first_group,
    std::uint64_t group_count, std::uint64_t limit, const Target& target,
    const char* label, FibreKernel kernel,
    const CandidateCallback* candidate_callback = nullptr,
    const ProgressCallback* progress_callback = nullptr);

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
