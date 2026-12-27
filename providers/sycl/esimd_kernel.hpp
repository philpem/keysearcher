/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Intel Explicit SIMD (ESIMD) diagnostic search kernel using native hardware
 * 3-input Boolean Function instructions (esimd::bfn).
 *
 * Why ESIMD is kept alongside ordinary SYCL:
 * - Ordinary SYCL passes factored Boolean expressions to Intel IGC, which only
 *   fuses 2-op pairs into bfn (~140-160 instructions per NLF clock on bmg-g31).
 * - ESIMD exposes esimd::bfn<TruthTable>(src0, src1, src2) directly, lowering
 *   every one of the 59 composite S-box gates to a single hardware bfn
 *   instruction (~86 instructions/clock, 0 B spill on bmg-g31 in 256-GRF mode).
 * - ESIMD kernels require an Intel Level Zero GPU and do not execute on the
 *   CI CPU OpenCL runtime. With -fsycl-device-code-split=per_kernel, this
 *   kernel lives in its own device image and is exposed only as an opt-in
 *   --gpu-performance-log variant until physically qualified on Arc hardware.
 */
#pragma once

#include "bitslice_device.hpp"
#include "../../src/cpu_cmd05_constants.h"
#include "../../src/gpu/fibre_work.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

namespace keysearcher::sycl_provider::esimd_detail {

namespace esimd = sycl::ext::intel::esimd;

inline constexpr std::uint32_t kEsimdLanes = 16U;
inline constexpr std::uint32_t kEsimdThreadsPerRecord = 8U;   /* 8 * 16 = 128 segments */
inline constexpr std::uint32_t kEsimdThreadsPerGroup = 4U;    /* 4 * 16 = 64 logical items */
inline constexpr std::uint32_t kKeyPlaneCount = 56U;
inline constexpr std::uint32_t kDataPlaneCount = 64U;
inline constexpr std::uint32_t kPlaneBytes = kEsimdLanes * sizeof(std::uint32_t);
inline constexpr std::uint32_t kThreadSlmBytes =
    (kKeyPlaneCount + kDataPlaneCount) * kPlaneBytes;
inline constexpr std::uint32_t kGroupSlmBytes =
    kEsimdThreadsPerGroup * kThreadSlmBytes;

/* Thin 16-lane SIMD32 wrapper satisfying BitsliceCore's vector-word contract. */
struct EsimdWord {
    esimd::simd<std::uint32_t, kEsimdLanes> v;

    EsimdWord() = default;
    inline __attribute__((always_inline)) EsimdWord(std::uint32_t scalar)
        : v(scalar)
    {
    }
    inline __attribute__((always_inline)) explicit EsimdWord(
        esimd::simd<std::uint32_t, kEsimdLanes> value)
        : v(value)
    {
    }

    inline __attribute__((always_inline)) EsimdWord operator~() const
    {
        return EsimdWord(~v);
    }
    inline __attribute__((always_inline)) EsimdWord operator^(
        const EsimdWord& other) const
    {
        return EsimdWord(v ^ other.v);
    }
    inline __attribute__((always_inline)) EsimdWord operator&(
        const EsimdWord& other) const
    {
        return EsimdWord(v & other.v);
    }
    inline __attribute__((always_inline)) EsimdWord operator|(
        const EsimdWord& other) const
    {
        return EsimdWord(v | other.v);
    }
    inline __attribute__((always_inline)) EsimdWord& operator^=(
        const EsimdWord& other)
    {
        v ^= other.v;
        return *this;
    }
    inline __attribute__((always_inline)) EsimdWord& operator&=(
        const EsimdWord& other)
    {
        v &= other.v;
        return *this;
    }
    inline __attribute__((always_inline)) EsimdWord& operator|=(
        const EsimdWord& other)
    {
        v |= other.v;
        return *this;
    }
};

/* ESIMD BitsliceCore primitive emitting a single hardware bfn instruction per
 * ternary gate.
 *
 * Truth-table bit mapping verification:
 *   esimd::bfn_t::x = 0xAA (src0, bit 0), y = 0xCC (src1, bit 1),
 *   z = 0xF0 (src2, bit 2).
 *   BitsliceCore::ternary<TruthTable>(input2, input1, input0) indexes bit
 *   (4*input2 + 2*input1 + input0), so passing (input0, input1, input2) to
 *   esimd::bfn<TruthTable> matches all 256 truth tables bit-for-bit. */
struct EsimdBfnPrimitive {
    using Word = EsimdWord;
    static constexpr bool kTernaryIsNative = true;
    static constexpr bool kWordIsVector = true;

    template <std::uint8_t TruthTable>
    static inline __attribute__((always_inline)) Word ternary(
        Word input2, Word input1, Word input0)
    {
        return EsimdWord(
            esimd::bfn<static_cast<esimd::bfn_t>(TruthTable)>(
                input0.v, input1.v, input2.v));
    }

    static inline __attribute__((always_inline)) bool mask_is_zero(Word active)
    {
        return !(active.v != 0U).any();
    }
};

using EsimdCompactCore =
    gpu::BitsliceCore<EsimdBfnPrimitive, true, true>;

/* 64-byte SIMD16 block-accessed SLM storage for one ESIMD thread's 56 key
 * planes and 64 data planes. Every read/write lowers to one 16-dword SLM block
 * message with zero bank conflicts and zero cross-thread synchronization. */
struct EsimdSlmPlaneProxy {
    std::uint32_t byte_offset;

    inline __attribute__((always_inline)) operator EsimdWord() const
    {
        return EsimdWord(
            esimd::slm_block_load<std::uint32_t, kEsimdLanes>(byte_offset));
    }

    inline __attribute__((always_inline)) EsimdSlmPlaneProxy& operator=(
        const EsimdWord& value)
    {
        esimd::slm_block_store<std::uint32_t, kEsimdLanes>(
            byte_offset, value.v);
        return *this;
    }

    /* Proxy-to-proxy assignment must load the source plane and store its
     * value into this plane. Without this overload the compiler-generated
     * copy assignment would copy only byte_offset, silently skipping the SLM
     * write in shifts such as data[byte][bit] = data[byte - 1][bit]. */
    inline __attribute__((always_inline)) EsimdSlmPlaneProxy& operator=(
        const EsimdSlmPlaneProxy& other)
    {
        return *this = static_cast<EsimdWord>(other);
    }
};

struct EsimdSlmKeyPlanes {
    std::uint32_t base_bytes;

    inline __attribute__((always_inline)) EsimdSlmPlaneProxy operator[](
        std::size_t plane) const
    {
        return EsimdSlmPlaneProxy{
            base_bytes + static_cast<std::uint32_t>(plane) * kPlaneBytes};
    }
};

struct EsimdSlmDataPlanes {
    struct Row {
        std::uint32_t row_bytes;

        inline __attribute__((always_inline)) EsimdSlmPlaneProxy operator[](
            std::size_t bit) const
        {
            return EsimdSlmPlaneProxy{
                row_bytes + static_cast<std::uint32_t>(bit) * kPlaneBytes};
        }
    };

    std::uint32_t base_bytes;

    inline __attribute__((always_inline)) Row operator[](std::size_t byte) const
    {
        return Row{
            base_bytes + static_cast<std::uint32_t>(byte) * 8U * kPlaneBytes};
    }
};

struct ConstRoundRotations {
    inline __attribute__((always_inline)) std::uint8_t operator[](
        int round) const noexcept
    {
        return cmd05_round_key[round];
    }
};

struct ConstRoundModes {
    inline __attribute__((always_inline)) std::uint8_t operator[](
        int round) const noexcept
    {
        return cmd05_round_mode[round];
    }
};

struct EsimdRound7Inputs {
    const gpu::FibreWork* work;
    const std::uint16_t* pair_choices;
    std::uint8_t expected_round7;
    std::uint32_t* survivor_count;
    gpu::Round7Survivor* survivors;
    std::size_t logical_esimd_threads;
};

/* Explicitly request 256 GRFs so IGC compiles the ESIMD round-7 kernel with
 * zero register spills on Battlemage (bmg-g31) and Alchemist (dg2). */
class EsimdBfn59SlmKeyDataRound7Kernel;

struct EsimdBfn59SlmKeyDataRound7Operation {
    EsimdRound7Inputs inputs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const
    {
        /* The Intel Vector Compiler (VC) ESIMD backend honours
         * maximum_registers<256> per kernel (whereas grf_size<256> is only
         * wired to the scalar IGC backend), eliminating all spills on
         * Battlemage (bmg-g31) and Alchemist (dg2) without a global flag. */
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::maximum_registers<256>};
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL
    {
        esimd::slm_init<kGroupSlmBytes>();
        const std::size_t tid = item.get_global_linear_id();
        if (tid >= inputs.logical_esimd_threads) {
            return;
        }
        const std::uint32_t local_tid =
            static_cast<std::uint32_t>(item.get_local_linear_id());
        const std::size_t record_index = tid / kEsimdThreadsPerRecord;
        const std::uint32_t segment_base =
            static_cast<std::uint32_t>(tid % kEsimdThreadsPerRecord) *
            kEsimdLanes;
        const gpu::FibreWork record = inputs.work[record_index];
        const std::uint32_t first_local_base = segment_base * 32U;
        if (first_local_base >= record.candidate_count) {
            return;
        }

        const std::uint32_t kp_base = local_tid * kThreadSlmBytes;
        const std::uint32_t dp_base = kp_base + kKeyPlaneCount * kPlaneBytes;
        EsimdSlmKeyPlanes key_planes{kp_base};
        EsimdSlmDataPlanes data_planes{dp_base};

        /* Zero all 56 key planes before transposing active lanes. */
        const EsimdWord zero_word(0U);
        for (unsigned plane = 0U; plane < kKeyPlaneCount; ++plane) {
            key_planes[plane] = zero_word;
        }

        /* Build the 16-lane validity mask and transpose up to 16 * 32 = 512
         * candidates belonging to this FibreWork record into SLM key planes. */
        esimd::simd<std::uint32_t, kEsimdLanes> valid_mask(0U);
        for (std::uint32_t simd_lane = 0U; simd_lane < kEsimdLanes;
             ++simd_lane) {
            const std::uint32_t first_local =
                first_local_base + simd_lane * 32U;
            if (first_local >= record.candidate_count) {
                break;
            }
            const std::uint32_t remaining =
                record.candidate_count - first_local;
            const std::uint32_t candidate_count =
                remaining < 32U ? remaining : 32U;
            valid_mask[static_cast<int>(simd_lane)] =
                candidate_count == 32U
                    ? UINT32_C(0xFFFFFFFF)
                    : ((UINT32_C(1) << candidate_count) - 1U);

            /* Transpose 32 candidates for one SIMD lane into 56 32-bit words,
             * then store each word into its column in SLM. */
            for (unsigned byte = 0U; byte < 7U; ++byte) {
                std::uint32_t byte_planes[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
                for (std::uint32_t bit_lane = 0U; bit_lane < candidate_count;
                     ++bit_lane) {
                    std::uint8_t key[7];
                    SyclNative59Core::bitslice_unpack_fibre_key(
                        record, inputs.pair_choices, first_local + bit_lane,
                        key);
                    const std::uint32_t key_byte = key[byte];
                    for (unsigned bit = 0U; bit < 8U; ++bit) {
                        byte_planes[bit] |=
                            ((key_byte >> bit) & 1U) << bit_lane;
                    }
                }
                for (unsigned bit = 0U; bit < 8U; ++bit) {
                    const std::uint32_t plane = byte * 8U + bit;
                    const esimd::simd<std::uint32_t, 1> offset(
                        kp_base + plane * kPlaneBytes + simd_lane * 4U);
                    const esimd::simd<std::uint32_t, 1> value(byte_planes[bit]);
                    esimd::slm_scatter<std::uint32_t, 1>(offset, value);
                }
            }
        }

        /* Initialise data[0] from the fibre's shared round-23 output byte and
         * copy key_planes[0..55] into data[1..7][0..7]. */
        for (unsigned bit = 0U; bit < 8U; ++bit) {
            const bool set = ((record.first_round_output >> bit) & 1U) != 0U;
            data_planes[0][bit] = set ? EsimdWord(valid_mask) : zero_word;
        }
        for (unsigned byte = 0U; byte < 7U; ++byte) {
            for (unsigned bit = 0U; bit < 8U; ++bit) {
                const EsimdWord plane = key_planes[byte * 8U + bit];
                data_planes[byte + 1U][bit] = plane;
            }
        }

        /* Execute rounds 22..7 with native 1-instruction hardware bfn. */
        const EsimdWord active = EsimdCompactCore::bitslice_run_through_round7(
            key_planes, data_planes, EsimdWord(valid_mask),
            ConstRoundRotations{}, ConstRoundModes{}, inputs.expected_round7);

        if (!(active.v != 0U).any()) {
            return;
        }

        /* Unpack each surviving candidate's post-round-7 state from SLM into a
         * 16-byte gpu::Round7Survivor entry for Round7SurvivorVerifyKernel. */
        for (std::uint32_t simd_lane = 0U; simd_lane < kEsimdLanes;
             ++simd_lane) {
            std::uint32_t mask = active.v[static_cast<int>(simd_lane)];
            if (mask == 0U) {
                continue;
            }
            const std::uint32_t first_local =
                first_local_base + simd_lane * 32U;
            while (mask != 0U) {
                const std::uint32_t bit_lane =
                    static_cast<std::uint32_t>(__builtin_ctz(mask));
                const esimd::simd<std::uint32_t, 1> zero_offset(0U);
                const esimd::simd<std::uint32_t, 1> old_slot =
                    esimd::atomic_update<esimd::atomic_op::inc, std::uint32_t,
                                         1>(
                        inputs.survivor_count, zero_offset,
                        esimd::simd_mask<1>(1));
                const std::uint32_t slot = old_slot[0];
                if (slot <
                    static_cast<std::uint32_t>(gpu::kRound7SurvivorCapacity)) {
                    gpu::Round7Survivor entry{};
                    entry.work_index = static_cast<std::uint32_t>(record_index);
                    entry.local_candidate = first_local + bit_lane;
                    for (unsigned byte = 0U; byte < 8U; ++byte) {
                        std::uint8_t state_byte = 0U;
                        for (unsigned bit = 0U; bit < 8U; ++bit) {
                            const std::uint32_t addr =
                                dp_base + (byte * 8U + bit) * kPlaneBytes +
                                simd_lane * 4U;
                            const esimd::simd<std::uint32_t, 1> plane_word =
                                esimd::slm_gather<std::uint32_t, 1>(
                                    esimd::simd<std::uint32_t, 1>(addr));
                            state_byte = static_cast<std::uint8_t>(
                                state_byte |
                                (((plane_word[0] >> bit_lane) & 1U) << bit));
                        }
                        entry.data[byte] = state_byte;
                    }
                    inputs.survivors[slot] = entry;
                }
                mask &= mask - 1U;
            }
        }
    }
};

}  // namespace keysearcher::sycl_provider::esimd_detail
