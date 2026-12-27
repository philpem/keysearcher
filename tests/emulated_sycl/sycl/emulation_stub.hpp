/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Minimal host emulation of the Intel SYCL/ESIMD surface used by
 * providers/sycl/esimd_kernel.hpp. The provider kernel is compiled unchanged
 * against these stubs so portable CI builds can execute its exact control
 * flow, transposition, SLM proxy and survivor extraction on the CPU.
 *
 * The host harness runs work-items sequentially with private, disjoint SLM
 * regions, as the ESIMD kernel does not communicate through SLM across work
 * items. This covers algorithmic and data-layout correctness only. It does
 * not model Intel GPU execution resources, instruction selection, cache
 * effects, driver compilation or hardware timing; physical Arc hardware
 * remains the final qualification for those properties.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef SYCL_ESIMD_KERNEL
#define SYCL_ESIMD_KERNEL
#endif

namespace keysearcher_test_esimd_emulation {

inline std::vector<std::uint8_t> slm_storage;

inline void check_slm_range(std::size_t offset, std::size_t size)
{
    if (offset > slm_storage.size() || size > slm_storage.size() - offset) {
        throw std::out_of_range(
            "emulated ESIMD SLM access outside kernel allocation");
    }
}

}  // namespace keysearcher_test_esimd_emulation

/* The emulated kernel spends almost all of its CPU time in these small
 * vector-word helpers. Keeping them out of line and optimising only the
 * helpers avoids GCC spending minutes optimising the fully inlined bitsliced
 * core while still making host correctness runs quick in unoptimised builds. */
#if defined(__GNUC__) && !defined(__clang__)
#define KEYSEARCHER_EMULATION_HOT \
    inline __attribute__((noinline, optimize("O2")))
#else
#define KEYSEARCHER_EMULATION_HOT inline
#endif

namespace sycl {

template <int Dimensions>
class nd_item {
public:
    nd_item(std::size_t global_linear_id, std::size_t local_linear_id)
        : global_linear_id_(global_linear_id),
          local_linear_id_(local_linear_id)
    {
    }

    std::size_t get_global_linear_id() const { return global_linear_id_; }
    std::size_t get_local_linear_id() const { return local_linear_id_; }

private:
    std::size_t global_linear_id_;
    std::size_t local_linear_id_;
};

namespace ext {
namespace oneapi {
namespace experimental {

struct properties_tag {
};

struct properties {
    template <typename... Args>
    explicit properties(Args&&...) noexcept
    {
    }
};

}  // namespace experimental
}  // namespace oneapi

namespace intel {
namespace experimental {

template <int Registers>
struct maximum_registers_value {
};

template <int Registers>
inline constexpr maximum_registers_value<Registers> maximum_registers{};

}  // namespace experimental

namespace esimd {

enum class bfn_t : std::uint8_t {
};

enum class atomic_op : unsigned char {
    inc,
};

template <int Width>
struct simd_mask {
    simd_mask() = default;

    explicit simd_mask(bool value)
    {
        bits_.fill(value);
    }

    bool any() const
    {
        for (const bool bit : bits_) {
            if (bit) {
                return true;
            }
        }
        return false;
    }

    bool operator[](int index) const
    {
        return bits_[static_cast<std::size_t>(index)];
    }

    bool& operator[](int index)
    {
        return bits_[static_cast<std::size_t>(index)];
    }

private:
    std::array<bool, static_cast<std::size_t>(Width)> bits_{};
};

template <typename T, int Width>
class simd {
public:
    simd() = default;

    simd(T value)
    {
        values_.fill(value);
    }

    T& operator[](int index)
    {
        return values_[static_cast<std::size_t>(index)];
    }

    const T& operator[](int index) const
    {
        return values_[static_cast<std::size_t>(index)];
    }

    KEYSEARCHER_EMULATION_HOT simd operator~() const
    {
        simd result;
        for (std::size_t index = 0U; index < values_.size(); ++index) {
            result.values_[index] = static_cast<T>(~values_[index]);
        }
        return result;
    }

    KEYSEARCHER_EMULATION_HOT simd operator^(const simd& other) const
    {
        simd result;
        for (std::size_t index = 0U; index < values_.size(); ++index) {
            result.values_[index] =
                static_cast<T>(values_[index] ^ other.values_[index]);
        }
        return result;
    }

    KEYSEARCHER_EMULATION_HOT simd operator&(const simd& other) const
    {
        simd result;
        for (std::size_t index = 0U; index < values_.size(); ++index) {
            result.values_[index] =
                static_cast<T>(values_[index] & other.values_[index]);
        }
        return result;
    }

    KEYSEARCHER_EMULATION_HOT simd operator|(const simd& other) const
    {
        simd result;
        for (std::size_t index = 0U; index < values_.size(); ++index) {
            result.values_[index] =
                static_cast<T>(values_[index] | other.values_[index]);
        }
        return result;
    }

    KEYSEARCHER_EMULATION_HOT simd& operator^=(const simd& other)
    {
        for (std::size_t index = 0U; index < values_.size(); ++index) {
            values_[index] =
                static_cast<T>(values_[index] ^ other.values_[index]);
        }
        return *this;
    }

    KEYSEARCHER_EMULATION_HOT simd& operator&=(const simd& other)
    {
        for (std::size_t index = 0U; index < values_.size(); ++index) {
            values_[index] =
                static_cast<T>(values_[index] & other.values_[index]);
        }
        return *this;
    }

    KEYSEARCHER_EMULATION_HOT simd& operator|=(const simd& other)
    {
        for (std::size_t index = 0U; index < values_.size(); ++index) {
            values_[index] =
                static_cast<T>(values_[index] | other.values_[index]);
        }
        return *this;
    }

private:
    std::array<T, static_cast<std::size_t>(Width)> values_{};
};

template <typename T, int Width>
simd_mask<Width> operator!=(const simd<T, Width>& left, T right)
{
    simd_mask<Width> mask;
    for (int index = 0; index < Width; ++index) {
        mask[index] = left[index] != right;
    }
    return mask;
}

/* Software implementation of the hardware bfn truth-table operation. The
 * truth-table bit index is (src2 << 2) | (src1 << 1) | src0, matching the
 * Intel bfn argument mapping documented in esimd_kernel.hpp. */
template <bfn_t TruthTable>
inline std::uint32_t apply_bfn(
    std::uint32_t src0, std::uint32_t src1, std::uint32_t src2)
{
    constexpr unsigned table = static_cast<unsigned>(TruthTable);
    std::uint32_t result = 0U;
    if constexpr ((table & 0x01U) != 0U) {
        result |= ~src0 & ~src1 & ~src2;
    }
    if constexpr ((table & 0x02U) != 0U) {
        result |= src0 & ~src1 & ~src2;
    }
    if constexpr ((table & 0x04U) != 0U) {
        result |= ~src0 & src1 & ~src2;
    }
    if constexpr ((table & 0x08U) != 0U) {
        result |= src0 & src1 & ~src2;
    }
    if constexpr ((table & 0x10U) != 0U) {
        result |= ~src0 & ~src1 & src2;
    }
    if constexpr ((table & 0x20U) != 0U) {
        result |= src0 & ~src1 & src2;
    }
    if constexpr ((table & 0x40U) != 0U) {
        result |= ~src0 & src1 & src2;
    }
    if constexpr ((table & 0x80U) != 0U) {
        result |= src0 & src1 & src2;
    }
    return result;
}

template <bfn_t TruthTable, int Width>
KEYSEARCHER_EMULATION_HOT simd<std::uint32_t, Width> bfn(
    const simd<std::uint32_t, Width>& src0,
    const simd<std::uint32_t, Width>& src1,
    const simd<std::uint32_t, Width>& src2)
{
    simd<std::uint32_t, Width> result;
    for (int index = 0; index < Width; ++index) {
        result[index] = apply_bfn<TruthTable>(
            src0[index], src1[index], src2[index]);
    }
    return result;
}

template <std::size_t Bytes>
void slm_init()
{
    keysearcher_test_esimd_emulation::slm_storage.assign(Bytes, 0U);
}

template <typename T, int Width>
simd<T, Width> slm_block_load(std::uint32_t byte_offset)
{
    keysearcher_test_esimd_emulation::check_slm_range(
        byte_offset, static_cast<std::size_t>(Width) * sizeof(T));
    simd<T, Width> result;
    for (int index = 0; index < Width; ++index) {
        T value{};
        std::memcpy(
            &value,
            keysearcher_test_esimd_emulation::slm_storage.data() +
                byte_offset + static_cast<std::size_t>(index) * sizeof(T),
            sizeof(T));
        result[index] = value;
    }
    return result;
}

template <typename T, int Width>
void slm_block_store(std::uint32_t byte_offset,
                     const simd<T, Width>& value)
{
    keysearcher_test_esimd_emulation::check_slm_range(
        byte_offset, static_cast<std::size_t>(Width) * sizeof(T));
    for (int index = 0; index < Width; ++index) {
        std::memcpy(
            keysearcher_test_esimd_emulation::slm_storage.data() +
                byte_offset + static_cast<std::size_t>(index) * sizeof(T),
            &value[index], sizeof(T));
    }
}

template <typename T, int Width>
simd<T, Width> slm_gather(
    const simd<std::uint32_t, Width>& byte_offsets)
{
    simd<T, Width> result;
    for (int index = 0; index < Width; ++index) {
        const std::size_t offset = byte_offsets[index];
        keysearcher_test_esimd_emulation::check_slm_range(offset, sizeof(T));
        T value{};
        std::memcpy(
            &value,
            keysearcher_test_esimd_emulation::slm_storage.data() + offset,
            sizeof(T));
        result[index] = value;
    }
    return result;
}

template <typename T, int Width>
void slm_scatter(const simd<std::uint32_t, Width>& byte_offsets,
                 const simd<T, Width>& value)
{
    for (int index = 0; index < Width; ++index) {
        const std::size_t offset = byte_offsets[index];
        keysearcher_test_esimd_emulation::check_slm_range(offset, sizeof(T));
        std::memcpy(
            keysearcher_test_esimd_emulation::slm_storage.data() + offset,
            &value[index], sizeof(T));
    }
}

template <atomic_op Operation, typename T, int Width>
simd<T, Width> atomic_update(T* pointer,
                             const simd<std::uint32_t, Width>& byte_offsets,
                             const simd_mask<Width>& mask)
{
    static_assert(Operation == atomic_op::inc,
                  "host ESIMD emulation only supports atomic inc");
    simd<T, Width> previous;
    for (int index = 0; index < Width; ++index) {
        if (!mask[index]) {
            continue;
        }
        const std::size_t offset =
            byte_offsets[index] / static_cast<std::uint32_t>(sizeof(T));
        T* element = pointer + offset;
        const T old_value = *element;
        previous[index] = old_value;
        *element = static_cast<T>(old_value + 1U);
    }
    return previous;
}

}  // namespace esimd
}  // namespace intel
}  // namespace ext
}  // namespace sycl
