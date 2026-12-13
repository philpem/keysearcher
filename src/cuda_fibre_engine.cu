/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA fibre engine imported from the CMD05 recovery prototype. The optimized
 * scalar and word-bitsliced kernels are retained intact while the command-line
 * boundary is being adapted to the common worker API. Network and durable-state
 * responsibilities remain outside this translation unit.
 *
 * Search predicate: crypto_decrypt(K, K || 00) equals an eight-byte campaign
 * target supplied at runtime. The historical CMD05 recovery target is the
 * command-line default. K is the seven-byte verification key at packet bytes
 * 35..41.
 * The cipher and NLF model are those in bsb-acm-re/emulator/nlf.c and
 * bsb-acm-re/NLF.md, derived from hacktv/src/eurocypher.c (commit
 * 8784354, GPLv3).
 *
 * Fibre searches share the expensive first round between equal key-pair
 * sums. The default fibre kernel then evaluates 32 candidates per CUDA thread
 * with uint32_t bitplanes, circular LFSR state and LOP3 S-box networks. The
 * scalar fibre kernel is retained as an explicit regression and compatibility
 * path.
 *
 * Build for the RTX 4060 (sm_89):
 *   nvcc -O3 -arch=sm_89 -o gpu_cmd05_verifier gpu_cmd05_verifier.cu
 *
 * Usage:
 *   --test k0 k1 k2 k3 k4 k5 k6   print the eight-byte decrypt result
 *   --bench N                     time N counter candidates
 *   --search START N              search counter keys START..START+N-1
 *   --fibre-bench N               benchmark pair-sum fibre enumeration
 *   --fibre-search START N        search N first-round fibre groups
 *   --fibre-validate N [START]    compare full and fibre decryptions
 *   --bitslice-fibre-validate N   compare scalar and bitsliced fibre outputs
 *   --scalar-fibre-bench N        benchmark the retained scalar fibre path
 *   --keys FILE                   search raw seven-byte dictionary lines
 *   --hex-keys FILE               search hexadecimal dictionary lines
 *   --mask PATTERN [--limit N]    search a character-mask keyspace
 *   --fibre-mask PATTERN          search a mask in pair-sum fibre order
 *   --mask PATTERN --show N       print the first N mask candidates
 *
 * Counter mode maps the 56-bit counter value little-endian into the seven
 * key bytes.  Dictionary and mask modes test only candidates in the chosen
 * format, which is the useful option when the factory key is a human-chosen
 * string rather than an arbitrary 56-bit value.
 */

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include <keysearcher/cuda_backend.hpp>

#include "cuda_native_backend.hpp"

#define POLY_A      0x100D4E63u
#define POLY_B      0x04C11DB7u
#define POLY_B_ALT  0x0FC22F87u
#define GALOIS_A    0x8806A731u
#define GALOIS_B    0x82608EDBu
#define GALOIS_ALT  0x87E117C3u

#define SBOX1       0xDE21F58480BF0B76ULL
#define SBOX2       0x4E8D36B867946279ULL
#define SBOX3       0xD089BE5A3DCB5027ULL
#define SBOX4       0xC731CE5272B806CFULL
#define SBOX5_OUT   0xBF7CC80120916E7FULL
#define SBOX5_FB    0x89F16F487662067EULL

#define SLOW_BIT    62

__device__ __constant__ uint8_t round_key[24] = {
    1, 6, 2, 5, 1, 4, 0, 3, 6, 4, 0, 2, 1, 0, 2, 5,
    1, 3, 4, 3, 6, 5, 5, 2
};

__device__ __constant__ uint8_t round_mode[24] = {
    0xE1, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0xE1
};

__device__ __constant__ uint8_t expected[8] = {
    0xA0, 0x86, 0x0C, 0x28, 0x4E, 0x94, 0xB9, 0xB6
};

/* The historical recovery target remains the standalone CLI default. Search
 * commands may replace it with --target so test and production campaigns use
 * the same binary and kernel. */
static uint8_t host_expected[8] = {
    0xA0, 0x86, 0x0C, 0x28, 0x4E, 0x94, 0xB9, 0xB6
};

struct nlf_state {
    uint32_t a, b;
    uint8_t q, fb_a, fb_b, sbox5_fb, poly_sel, out, shift;
};

__device__ __forceinline__ uint8_t bit32(uint32_t v, int n)
{
    return (uint8_t)((v >> n) & 1u);
}

__device__ __forceinline__ uint8_t sbox_bit(int table, int idx)
{
    switch (table) {
    case 0: return (uint8_t)((SBOX1 >> idx) & 1u);
    case 1: return (uint8_t)((SBOX2 >> idx) & 1u);
    case 2: return (uint8_t)((SBOX3 >> idx) & 1u);
    case 3: return (uint8_t)((SBOX4 >> idx) & 1u);
    case 4: return (uint8_t)((SBOX5_OUT >> idx) & 1u);
    default: return (uint8_t)((SBOX5_FB >> idx) & 1u);
    }
}

/* Shared-memory S-box lookup.  The tables are 6 x 64 bytes; sharing them
 * avoids divergent constant-memory reads in the inner clock loop. */
__device__ __forceinline__ uint8_t lookup(const uint8_t *sbox, int table,
        uint8_t i0, uint8_t i1, uint8_t i2, uint8_t i3, uint8_t i4, uint8_t i5)
{
    unsigned idx = (unsigned)i0 | ((unsigned)i1 << 1) |
                   ((unsigned)i2 << 2) | ((unsigned)i3 << 3) |
                   ((unsigned)i4 << 4) | ((unsigned)i5 << 5);
    return sbox[table * 64 + idx];
}

__device__ __forceinline__ uint8_t mux(uint8_t sel, uint8_t y, uint8_t z)
{
    return (uint8_t)(z ^ ((z ^ y) & (uint8_t)(0u - (unsigned)sel)));
}

__device__ __forceinline__ void nlf_clock(nlf_state *g, int poly_even,
                                          const uint8_t *sbox)
{
    uint32_t a = g->a;
    uint32_t b = g->b;
    uint8_t q = g->q;

    uint8_t s1 = lookup(sbox, 0,
        bit32(b, 10), mux(bit32(a, 15), bit32(b, 24), bit32(b, 4)),
        bit32(b, 17), bit32(a, 7),
        mux(bit32(b, 26), bit32(a, 17), bit32(a, 13)), bit32(a, 27));

    uint8_t s2 = lookup(sbox, 1,
        bit32(b, 30), mux(bit32(a, 9), bit32(b, 7), bit32(b, 15)),
        bit32(b, 20), bit32(a, 1),
        mux(bit32(b, 11), bit32(a, 18), bit32(a, 22)), bit32(a, 30));

    uint8_t s3 = lookup(sbox, 2,
        bit32(b, 8), mux(bit32(a, 3), bit32(b, 27), bit32(b, 18)),
        bit32(b, 23), bit32(a, 20),
        mux(bit32(b, 5), bit32(a, 28), bit32(a, 14)), bit32(a, 10));

    uint8_t s4 = lookup(sbox, 3,
        bit32(b, 21), mux(bit32(a, 29), bit32(b, 12), bit32(b, 28)),
        bit32(b, 6), bit32(a, 11),
        mux(bit32(b, 1), bit32(a, 25), bit32(a, 4)), bit32(a, 16));

    /* q is stored in S-box 5 index order, occupying bits [4:1]. */
    unsigned s5_index = (unsigned)g->fb_b | (unsigned)q |
                        ((unsigned)g->fb_a << 5);
    uint8_t s5_out = sbox[4 * 64 + s5_index];
    uint8_t s5_fb = sbox[5 * 64 + s5_index];

    uint8_t fb_a = (uint8_t)(a & 1u);
    uint8_t fb_b = (uint8_t)((b & 1u) ^ g->sbox5_fb);

    g->a = (a >> 1) ^ (fb_a ? GALOIS_A : 0u);
    g->b = (b >> 1) ^ (fb_b ? (g->poly_sel ? GALOIS_ALT : GALOIS_B) : 0u);

    if (poly_even)
        g->poly_sel = g->out;

    g->fb_a = fb_a;
    g->fb_b = fb_b;
    g->q = (uint8_t)((s1 << 4) | (s2 << 3) | (s3 << 2) | (s4 << 1));
    g->sbox5_fb = s5_fb;
    g->out = s5_out;
}

__device__ __forceinline__ void nlf_load(nlf_state *g, const uint8_t in[8])
{
    g->a = (uint32_t)in[0] | ((uint32_t)in[1] << 8) |
           ((uint32_t)in[2] << 16) | ((uint32_t)in[3] << 24);
    g->b = (uint32_t)in[4] | ((uint32_t)in[5] << 8) |
           ((uint32_t)in[6] << 16) | ((uint32_t)in[7] << 24);
    g->q = 0;
    g->fb_a = 0;
    g->fb_b = 0;
    g->sbox5_fb = 0;
    g->poly_sel = 0;
    g->out = 0;
    g->shift = 0;
}

/* Total byte-interface clocks for each $1401 value used by the cipher.
 * The values were measured against emulator/nlf.c. */
__device__ __forceinline__ int mode_clocks(uint8_t mode)
{
    switch (mode) {
    case 0x00: return 496;
    case 0x04: return 12896;
    case 0x1C: return 2026160;
    case 0xE1: return 26784;
    case 0xFB: return 114576;
    default:   return 496;
    }
}

/* Run a fixed number of clocks and return the last assembled byte.
 * The inner loop is unrolled sixteen clocks at a time; this measurably
 * improves instruction scheduling over the plain loop on sm_89. */
__device__ __forceinline__ uint8_t nlf_run(nlf_state *g, int total,
                                           const uint8_t *sbox)
{
    int clk = 0;
    int bits = total / SLOW_BIT;

    for (int i = 0; i < bits; i++) {
        for (int j = 0; j < SLOW_BIT - 17; j += 16) {
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
            nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        }
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
        g->shift = (uint8_t)((g->shift << 1) | g->out);
        nlf_clock(g, (clk & 1) == 0, sbox); clk++;
    }

    return g->shift;
}

/* Execute one of CMD $05's 24 cipher rounds.  The nonlinear-function result,
 * combined with the oldest state byte, enters the front of the eight-byte
 * shift register.  Returning that new byte lets the search path compare final
 * output bytes as soon as they become immutable. */
__device__ __forceinline__ uint8_t cmd05_round(const uint8_t k[7],
                                               uint8_t d[8], int round,
                                               const uint8_t *sbox)
{
    uint8_t in[8];
    nlf_state g;
    uint16_t sum = 0;
    int p = round_key[round];

    for (int i = 0; i < 7; i++) {
        sum = (uint16_t)(k[i] + d[6 - i] + (sum >> 8));
        in[(p + i + 1) % 7] = (uint8_t)(sum & 0xFF);
    }
    in[(p + 1) % 7] = (uint8_t)(in[(p + 1) % 7] + (sum >> 8));

    in[7] = 0;
    for (int i = 0; i < 7; i++)
        in[7] ^= in[i];

    nlf_load(&g, in);
    uint8_t nlf_result = nlf_run(&g, mode_clocks(round_mode[round]), sbox);

    uint8_t oldest = d[7];
    for (int i = 7; i >= 1; i--)
        d[i] = d[i - 1];
    d[0] = (uint8_t)(nlf_result ^ oldest);
    return d[0];
}

/* Run CMD $05's crypto_decrypt(key, data=key||00).  In verification mode,
 * rounds 7 through 0 produce final output bytes 7 through 0 respectively.
 * Comparing each byte immediately allows almost every rejected candidate to
 * avoid the remaining expensive nonlinear-function rounds.  Verification
 * accepts a null output pointer; decryption writes all eight output bytes. */
template <bool VerifyExpected>
__device__ __forceinline__ bool cmd05_finish(const uint8_t k[7], uint8_t d[8],
                                             int first_round, uint8_t out[8],
                                             const uint8_t *sbox)
{
    for (int round = first_round; round >= 8; round--)
        cmd05_round(k, d, round, sbox);

    for (int round = 7; round >= 0; round--) {
        uint8_t output_byte = cmd05_round(k, d, round, sbox);
        if (VerifyExpected && output_byte != expected[round])
            return false;
    }

    if (!VerifyExpected) {
        for (int i = 0; i < 8; i++)
            out[i] = d[i];
    }
    return true;
}

/* Run a complete CMD $05 transform.  Keeping state initialisation separate
 * from cmd05_finish() also permits a fibre search to supply the state after
 * the shared first round and continue at round 22. */
template <bool VerifyExpected>
__device__ __forceinline__ bool cmd05_transform(const uint8_t k[7],
                                                uint8_t out[8],
                                                const uint8_t *sbox)
{
    uint8_t d[8];

    for (int i = 0; i < 7; i++)
        d[i] = k[i];
    d[7] = 0;

    return cmd05_finish<VerifyExpected>(k, d, 23, out, sbox);
}

/* Continue after round 23 for keys with the same K + reverse(K) staging
 * value.  Round 23 leaves [h23,K0..K6], so only h23 is shared by the fibre;
 * the seven key bytes remain candidate-specific. */
template <bool VerifyExpected>
__device__ __forceinline__ bool cmd05_after_first_round(
        const uint8_t k[7], uint8_t first_round_output, uint8_t out[8],
        const uint8_t *sbox)
{
    uint8_t d[8];
    d[0] = first_round_output;
    for (int i = 0; i < 7; i++)
        d[i + 1] = k[i];

    return cmd05_finish<VerifyExpected>(k, d, 22, out, sbox);
}

__device__ __forceinline__ void cmd05_decrypt(const uint8_t k[7],
                                              uint8_t out[8],
                                              const uint8_t *sbox)
{
    cmd05_transform<false>(k, out, sbox);
}

__device__ __forceinline__ bool cmd05_matches_expected(const uint8_t k[7],
                                                       const uint8_t *sbox)
{
    return cmd05_transform<true>(k, NULL, sbox);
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

/* ------------------------------------------------------------------ */
/* First-round pair-sum fibre search                                  */
/* ------------------------------------------------------------------ */

/* One work record covers a bounded consecutive part of one fibre.  Pair
 * choices are packed as Klow | (Khigh << 8) in a separate immutable table.
 * The preparation kernel fills first_round_output before the search kernel
 * consumes the record. */
struct FibreWork {
    uint64_t group;
    uint32_t first_candidate;
    uint32_t pair_offset[3];
    uint16_t pair_count[3];
    uint16_t candidate_count;
    uint8_t middle_byte;
    uint8_t first_round_output;
    uint8_t reserved[6];
};

static_assert(sizeof(FibreWork) == 40, "unexpected FibreWork layout");

/* Matches are rare, but a target can have more than one valid seven-byte key.
 * Search kernels therefore retain every match in a bounded per-launch buffer
 * instead of stopping at the first candidate. The host fails explicitly if a
 * pathological target exceeds the buffer rather than silently losing keys. */
struct FibreMatch {
    uint64_t group;
    uint32_t candidate;
    uint8_t key[7];
    uint8_t reserved[5];
};

static_assert(sizeof(FibreMatch) == 24, "unexpected FibreMatch layout");

constexpr uint64_t fibre_match_capacity = 4096;

__device__ __forceinline__ void record_fibre_match(
        uint64_t group, uint32_t candidate, const uint8_t key[7],
        uint64_t *match_count, FibreMatch *matches)
{
    unsigned long long slot = atomicAdd(
        reinterpret_cast<unsigned long long *>(match_count), 1ULL);
    if (slot >= fibre_match_capacity)
        return;
    matches[slot].group = group;
    matches[slot].candidate = candidate;
#pragma unroll
    for (unsigned byte = 0; byte < 7; byte++)
        matches[slot].key[byte] = key[byte];
}

__device__ __forceinline__ void unpack_pair(uint16_t pair, uint8_t *low,
                                             uint8_t *high)
{
    *low = (uint8_t)pair;
    *high = (uint8_t)(pair >> 8);
}

__device__ __forceinline__ uint8_t first_round_output(const uint8_t key[7],
                                                       const uint8_t *sbox)
{
    uint8_t data[8];
    for (int i = 0; i < 7; i++)
        data[i] = key[i];
    data[7] = 0;
    return cmd05_round(key, data, 23, sbox);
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

/* ------------------------------------------------------------------ */
/* Thirty-two-candidate word-bitsliced fibre search                    */
/* ------------------------------------------------------------------ */

/* One CUDA thread evaluates 32 fibre candidates at once.  Each uint32_t is
 * one bitplane: bit n belongs to candidate n.  The key planes live in shared
 * memory so the NLF state and the 64 data planes can remain in registers
 * without exceeding the architectural register limit. */
struct BitslicedNlfState {
    uint32_t a[32];
    uint32_t b[32];
    uint32_t q[4];
    uint32_t feedback_a;
    uint32_t feedback_b;
    uint32_t sbox5_feedback;
    uint32_t polynomial_select;
    uint32_t output;
    uint32_t shift[8];
};

template <uint8_t TruthTable>
__device__ __forceinline__ uint32_t bitslice_lop3(uint32_t input2,
                                                  uint32_t input1,
                                                  uint32_t input0)
{
    uint32_t result;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(result)
        : "r"(input2), "r"(input1), "r"(input0), "n"(TruthTable));
    return result;
}

#include "bitslice_sbox_networks.cuh"

__device__ __forceinline__ uint32_t bitslice_select(uint32_t select,
                                                     uint32_t one,
                                                     uint32_t zero)
{
    /* LOP3 0xCA implements input2 ? input1 : input0. */
    return bitslice_lop3<0xCA>(select, one, zero);
}

/*
 * Advance one NLF clock while logical LFSR bit zero is stored at Head.
 *
 * A conventional bitsliced shift copies nearly every one of the 64 LFSR
 * planes on every clock. In circular form the unchanged planes remain in
 * place: only Galois tap destinations and B's new feedback plane are written.
 * Head is a template argument so every tap remains statically addressed and
 * the compiler can keep the complete state in registers.
 */
template <unsigned Head, bool UpdatePolynomial, bool AppendOutput>
__device__ __forceinline__ void bitslice_nlf_clock_circular(
        BitslicedNlfState *state)
{
    static_assert(Head < 32, "circular LFSR head must select one bitplane");

    uint32_t sbox1 = bitslice_sbox1(
        state->b[(Head + 10) & 31],
        bitslice_select(state->a[(Head + 15) & 31],
                        state->b[(Head + 24) & 31],
                        state->b[(Head + 4) & 31]),
        state->b[(Head + 17) & 31], state->a[(Head + 7) & 31],
        bitslice_select(state->b[(Head + 26) & 31],
                        state->a[(Head + 17) & 31],
                        state->a[(Head + 13) & 31]),
        state->a[(Head + 27) & 31]);
    uint32_t sbox2 = bitslice_sbox2(
        state->b[(Head + 30) & 31],
        bitslice_select(state->a[(Head + 9) & 31],
                        state->b[(Head + 7) & 31],
                        state->b[(Head + 15) & 31]),
        state->b[(Head + 20) & 31], state->a[(Head + 1) & 31],
        bitslice_select(state->b[(Head + 11) & 31],
                        state->a[(Head + 18) & 31],
                        state->a[(Head + 22) & 31]),
        state->a[(Head + 30) & 31]);
    uint32_t sbox3 = bitslice_sbox3(
        state->b[(Head + 8) & 31],
        bitslice_select(state->a[(Head + 3) & 31],
                        state->b[(Head + 27) & 31],
                        state->b[(Head + 18) & 31]),
        state->b[(Head + 23) & 31], state->a[(Head + 20) & 31],
        bitslice_select(state->b[(Head + 5) & 31],
                        state->a[(Head + 28) & 31],
                        state->a[(Head + 14) & 31]),
        state->a[(Head + 10) & 31]);
    uint32_t sbox4 = bitslice_sbox4(
        state->b[(Head + 21) & 31],
        bitslice_select(state->a[(Head + 29) & 31],
                        state->b[(Head + 12) & 31],
                        state->b[(Head + 28) & 31]),
        state->b[(Head + 6) & 31], state->a[(Head + 11) & 31],
        bitslice_select(state->b[(Head + 1) & 31],
                        state->a[(Head + 25) & 31],
                        state->a[(Head + 4) & 31]),
        state->a[(Head + 16) & 31]);
    uint32_t sbox5_output;
    uint32_t sbox5_feedback;
    bitslice_sbox5(
        state->feedback_b, state->q[3], state->q[2], state->q[1],
        state->q[0], state->feedback_a, &sbox5_output, &sbox5_feedback);

    uint32_t feedback_a = state->a[Head];
    uint32_t feedback_b = state->b[Head] ^ state->sbox5_feedback;
    uint32_t polynomial_select = state->polynomial_select;

#pragma unroll
    for (unsigned bit = 0; bit < 31; bit++) {
        uint32_t mask = 0u - ((GALOIS_A >> bit) & 1u);
        state->a[(Head + bit + 1) & 31] ^= feedback_a & mask;
    }

#pragma unroll
    for (unsigned bit = 0; bit < 31; bit++) {
        uint32_t normal_mask = 0u - ((GALOIS_B >> bit) & 1u);
        uint32_t difference_mask =
            0u - (((GALOIS_B ^ GALOIS_ALT) >> bit) & 1u);
        uint32_t selected_mask = normal_mask ^
            (polynomial_select & difference_mask);
        state->b[(Head + bit + 1) & 31] ^= feedback_b & selected_mask;
    }

    /* Advancing Head makes the old head plane the new logical bit 31. A's
     * feedback equals that old plane, so it is already correct in place. B's
     * feedback includes S-box state and must replace the old head plane. */
    state->b[Head] = feedback_b;

    if (UpdatePolynomial)
        state->polynomial_select = state->output;
    state->feedback_a = feedback_a;
    state->feedback_b = feedback_b;
    state->q[0] = sbox1;
    state->q[1] = sbox2;
    state->q[2] = sbox3;
    state->q[3] = sbox4;
    state->sbox5_feedback = sbox5_feedback;
    state->output = sbox5_output;

    if (AppendOutput) {
#pragma unroll
        for (int bit = 7; bit >= 1; bit--)
            state->shift[bit] = state->shift[bit - 1];
        state->shift[0] = sbox5_output;
    }
}

/*
 * Restore the canonical bit-zero-at-index-zero representation after an
 * eight-clock circular block. Each plane moves once; the former shift-based
 * implementation moved almost every plane on every clock.
 */
__device__ __forceinline__ void bitslice_rotate_left_eight(uint32_t value[32])
{
    uint32_t saved = value[0];
    value[0] = value[8];
    value[8] = value[16];
    value[16] = value[24];
    value[24] = saved;

    saved = value[1];
    value[1] = value[9];
    value[9] = value[17];
    value[17] = value[25];
    value[25] = saved;

    saved = value[2];
    value[2] = value[10];
    value[10] = value[18];
    value[18] = value[26];
    value[26] = saved;

    saved = value[3];
    value[3] = value[11];
    value[11] = value[19];
    value[19] = value[27];
    value[27] = saved;

    saved = value[4];
    value[4] = value[12];
    value[12] = value[20];
    value[20] = value[28];
    value[28] = saved;

    saved = value[5];
    value[5] = value[13];
    value[13] = value[21];
    value[21] = value[29];
    value[29] = saved;

    saved = value[6];
    value[6] = value[14];
    value[14] = value[22];
    value[22] = value[30];
    value[30] = saved;

    saved = value[7];
    value[7] = value[15];
    value[15] = value[23];
    value[23] = value[31];
    value[31] = saved;
}

/* Restore the canonical representation after the final six clocks. */
__device__ __forceinline__ void bitslice_rotate_left_six(uint32_t value[32])
{
    uint32_t saved = value[0];
    value[0] = value[6];
    value[6] = value[12];
    value[12] = value[18];
    value[18] = value[24];
    value[24] = value[30];
    value[30] = value[4];
    value[4] = value[10];
    value[10] = value[16];
    value[16] = value[22];
    value[22] = value[28];
    value[28] = value[2];
    value[2] = value[8];
    value[8] = value[14];
    value[14] = value[20];
    value[20] = value[26];
    value[26] = saved;

    saved = value[1];
    value[1] = value[7];
    value[7] = value[13];
    value[13] = value[19];
    value[19] = value[25];
    value[25] = value[31];
    value[31] = value[5];
    value[5] = value[11];
    value[11] = value[17];
    value[17] = value[23];
    value[23] = value[29];
    value[29] = value[3];
    value[3] = value[9];
    value[9] = value[15];
    value[15] = value[21];
    value[21] = value[27];
    value[27] = saved;
}

__device__ __forceinline__ void bitslice_nlf_eight_clocks_circular(
        BitslicedNlfState *state)
{
    bitslice_nlf_clock_circular<0, true, false>(state);
    bitslice_nlf_clock_circular<1, false, false>(state);
    bitslice_nlf_clock_circular<2, true, false>(state);
    bitslice_nlf_clock_circular<3, false, false>(state);
    bitslice_nlf_clock_circular<4, true, false>(state);
    bitslice_nlf_clock_circular<5, false, false>(state);
    bitslice_nlf_clock_circular<6, true, false>(state);
    bitslice_nlf_clock_circular<7, false, false>(state);
    bitslice_rotate_left_eight(state->a);
    bitslice_rotate_left_eight(state->b);
}

__device__ __forceinline__ void bitslice_nlf_final_six_clocks_circular(
        BitslicedNlfState *state)
{
    bitslice_nlf_clock_circular<0, true, false>(state);
    bitslice_nlf_clock_circular<1, false, false>(state);
    bitslice_nlf_clock_circular<2, true, false>(state);
    bitslice_nlf_clock_circular<3, false, false>(state);
    bitslice_nlf_clock_circular<4, true, true>(state);
    bitslice_nlf_clock_circular<5, false, false>(state);
    bitslice_rotate_left_six(state->a);
    bitslice_rotate_left_six(state->b);
}

__device__ __forceinline__ void bitslice_nlf_run(BitslicedNlfState *state,
                                                  int clocks)
{
    int output_bits = clocks / SLOW_BIT;
    for (int bit = 0; bit < output_bits; bit++) {
        /* One output period is 62 clocks. The output is sampled on clock 60,
         * then clock 61 completes the period before canonicalisation. */
#pragma unroll 1
        for (int group = 0; group < 7; group++)
            bitslice_nlf_eight_clocks_circular(state);
        bitslice_nlf_final_six_clocks_circular(state);
    }
}

__device__ __forceinline__ uint32_t bitslice_add_plane(uint32_t left,
                                                        uint32_t right,
                                                        uint32_t *carry)
{
    uint32_t result = bitslice_lop3<0x96>(left, right, *carry);
    *carry = bitslice_lop3<0xE8>(left, right, *carry);
    return result;
}

template <unsigned Rotation>
__device__ __forceinline__ void bitslice_cmd05_round(
        const uint32_t *key, uint32_t data[8][8], int clocks)
{
    static_assert(Rotation < 7, "round rotation must select a staging byte");

    uint32_t staged[8][8];
    uint32_t carry = 0;
#pragma unroll
    for (unsigned byte = 0; byte < 7; byte++) {
        unsigned target = (Rotation + byte + 1) % 7;
#pragma unroll
        for (unsigned bit = 0; bit < 8; bit++) {
            staged[target][bit] = bitslice_add_plane(
                key[byte * 8 + bit], data[6 - byte][bit], &carry);
        }
    }

    constexpr unsigned first_staged_byte = (Rotation + 1) % 7;
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        uint32_t next_carry = staged[first_staged_byte][bit] & carry;
        staged[first_staged_byte][bit] ^= carry;
        carry = next_carry;
    }

#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        staged[7][bit] = staged[0][bit] ^ staged[1][bit] ^
                         staged[2][bit] ^ staged[3][bit] ^
                         staged[4][bit] ^ staged[5][bit] ^
                         staged[6][bit];
    }

    BitslicedNlfState state{};
#pragma unroll
    for (unsigned bit = 0; bit < 32; bit++) {
        state.a[bit] = staged[bit / 8][bit % 8];
        state.b[bit] = staged[4 + bit / 8][bit % 8];
    }
    bitslice_nlf_run(&state, clocks);

    uint32_t oldest[8];
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++)
        oldest[bit] = data[7][bit];
#pragma unroll
    for (int byte = 7; byte >= 1; byte--) {
#pragma unroll
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte][bit] = data[byte - 1][bit];
    }
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++)
        data[0][bit] = state.shift[bit] ^ oldest[bit];
}

__device__ __forceinline__ void bitslice_round_dispatch(
        const uint32_t *key, uint32_t data[8][8], unsigned rotation,
        int clocks)
{
    switch (rotation) {
    case 0: bitslice_cmd05_round<0>(key, data, clocks); break;
    case 1: bitslice_cmd05_round<1>(key, data, clocks); break;
    case 2: bitslice_cmd05_round<2>(key, data, clocks); break;
    case 3: bitslice_cmd05_round<3>(key, data, clocks); break;
    case 4: bitslice_cmd05_round<4>(key, data, clocks); break;
    case 5: bitslice_cmd05_round<5>(key, data, clocks); break;
    case 6: bitslice_cmd05_round<6>(key, data, clocks); break;
    }
}

__device__ __forceinline__ uint32_t bitslice_expected_mask(
        const uint32_t value[8], uint8_t expected_value)
{
    uint32_t matches = 0xFFFFFFFFu;
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        matches &= (expected_value >> bit) & 1u
            ? value[bit] : ~value[bit];
    }
    return matches;
}

__device__ __forceinline__ void bitslice_unpack_fibre_key(
        const FibreWork &item, const uint16_t *pair_choices,
        uint32_t local, uint8_t key[7])
{
    uint32_t ordinal = item.first_candidate + local;
    uint32_t pair_index0 = ordinal % item.pair_count[0];
    ordinal /= item.pair_count[0];
    uint32_t pair_index1 = ordinal % item.pair_count[1];
    ordinal /= item.pair_count[1];
    uint32_t pair_index2 = ordinal;

    unpack_pair(pair_choices[item.pair_offset[0] + pair_index0],
                &key[0], &key[6]);
    unpack_pair(pair_choices[item.pair_offset[1] + pair_index1],
                &key[1], &key[5]);
    unpack_pair(pair_choices[item.pair_offset[2] + pair_index2],
                &key[2], &key[4]);
    key[3] = item.middle_byte;
}

__device__ __forceinline__ uint32_t bitslice_load_fibre_group(
        const FibreWork &item, const uint16_t *pair_choices,
        uint32_t first_local, uint32_t *key_planes, uint32_t data[8][8])
{
#pragma unroll
    for (unsigned plane = 0; plane < 56; plane++)
        key_planes[plane] = 0;

    uint32_t remaining = item.candidate_count - first_local;
    uint32_t candidate_count = remaining < 32 ? remaining : 32;
    for (uint32_t lane = 0; lane < candidate_count; lane++) {
        uint8_t key[7];
        bitslice_unpack_fibre_key(item, pair_choices, first_local + lane, key);
#pragma unroll
        for (unsigned byte = 0; byte < 7; byte++) {
#pragma unroll
            for (unsigned bit = 0; bit < 8; bit++) {
                key_planes[byte * 8 + bit] |=
                    static_cast<uint32_t>((key[byte] >> bit) & 1u) << lane;
            }
        }
    }

    uint32_t valid = candidate_count == 32
        ? 0xFFFFFFFFu : (1u << candidate_count) - 1u;
#pragma unroll
    for (unsigned bit = 0; bit < 8; bit++) {
        data[0][bit] = (item.first_round_output >> bit) & 1u ? valid : 0;
    }
#pragma unroll
    for (unsigned byte = 0; byte < 7; byte++) {
#pragma unroll
        for (unsigned bit = 0; bit < 8; bit++)
            data[byte + 1][bit] = key_planes[byte * 8 + bit];
    }
    return valid;
}

__device__ __forceinline__ uint32_t bitslice_finish_after_first_round(
        const uint32_t *key, uint32_t data[8][8], uint32_t active,
        bool reject_early)
{
    for (int round = 22; round >= 8; round--) {
        bitslice_round_dispatch(key, data, round_key[round],
                                mode_clocks(round_mode[round]));
    }

    for (int round = 7; round >= 0; round--) {
        bitslice_round_dispatch(key, data, round_key[round],
                                mode_clocks(round_mode[round]));
        active &= bitslice_expected_mask(data[0], expected[round]);
        if (reject_early && active == 0)
            return 0;
    }
    return active;
}

/* One block consumes the same bounded fibre record as the scalar kernel.
 * Each of its 128 threads owns up to 32 consecutive candidates. */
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
    uint32_t active = bitslice_load_fibre_group(
        item, pair_choices, first_local, key_planes[threadIdx.x], data);
    active = bitslice_finish_after_first_round(
        key_planes[threadIdx.x], data, active, true);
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
    uint32_t valid = bitslice_load_fibre_group(
        item, pair_choices, first_local, key_planes[threadIdx.x], data);
    bitslice_finish_after_first_round(
        key_planes[threadIdx.x], data, valid, false);

    unsigned candidate_count = __popc(valid);
    for (unsigned lane = 0; lane < candidate_count; lane++) {
        uint8_t key[7];
        bitslice_unpack_fibre_key(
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

static void die(cudaError_t e, const char *what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " +
                                 cudaGetErrorString(e));
}

/* Upload the process-level campaign target before launching a search kernel.
 * Keeping this operation at each public search boundary prevents a new search
 * mode from accidentally retaining the compile-time target in device memory. */
static void upload_expected_target()
{
    die(cudaMemcpyToSymbol(expected, host_expected, sizeof(host_expected)),
        "copy runtime target");
}

/* ------------------------------------------------------------------ */
/* Candidate sources for dictionary and mask searches                  */
/* ------------------------------------------------------------------ */

class CandidateSource {
public:
    virtual ~CandidateSource() {}
    virtual bool next(uint8_t key[7]) = 0;
    virtual uint64_t total() const { return 0; }   /* 0 means unknown */
    virtual uint64_t skipped() const { return 0; }
};

/* Enumerate every seven-byte palindrome exactly once.  The independent
 * bytes occupy key positions 0 through 3 in little-endian counter order;
 * positions 4 through 6 mirror positions 2 through 0. */
class PalindromeSource : public CandidateSource {
public:
    bool next(uint8_t key[7]) override
    {
        if (index_ >= total())
            return false;

        uint32_t value = (uint32_t)index_++;
        key[0] = (uint8_t)(value >> 0);
        key[1] = (uint8_t)(value >> 8);
        key[2] = (uint8_t)(value >> 16);
        key[3] = (uint8_t)(value >> 24);
        key[4] = key[2];
        key[5] = key[1];
        key[6] = key[0];
        return true;
    }

    uint64_t total() const override { return UINT64_C(1) << 32; }

private:
    uint64_t index_ = 0;
};

static void add_charset(std::vector<uint8_t> &dst, const char *s)
{
    for (const unsigned char *p = (const unsigned char *)s; *p; p++)
        dst.push_back(*p);
}

static void add_range(std::vector<uint8_t> &dst, int first, int last)
{
    for (int c = first; c <= last; c++)
        dst.push_back((uint8_t)c);
}

/* Parse a mask such as "BSB?d?d?d?d" into exactly seven byte positions.
 * Supported tokens:
 *   ?l lowercase, ?u uppercase, ?d digit, ?a lower+digit,
 *   ?A upper+digit, ?m mixed alnum, ?h lower hex, ?H upper hex,
 *   ?p printable ASCII, ?s symbols, ?b any byte, ?? literal '?',
 *   \xNN one byte, \\ literal backslash.
 * Literal characters are copied as single bytes. */
class MaskSource : public CandidateSource {
public:
    explicit MaskSource(const char *pattern)
    {
        build_positions(pattern);
        total_ = 1;
        for (size_t i = 0; i < positions_.size(); i++) {
            uint64_t n = positions_[i].size();
            if (total_ > UINT64_MAX / n)
                throw std::runtime_error("mask keyspace overflows 64 bits");
            total_ *= n;
        }
    }

    bool next(uint8_t key[7]) override
    {
        if (index_ >= total_)
            return false;

        uint64_t v = index_++;
        for (int p = 6; p >= 0; p--) {
            const std::vector<uint8_t> &pos = positions_[(size_t)p];
            key[p] = pos[(size_t)(v % pos.size())];
            v /= pos.size();
        }
        return true;
    }

    uint64_t total() const override { return total_; }

    const std::vector<std::vector<uint8_t>> &positions() const
    {
        return positions_;
    }

private:
    std::vector<std::vector<uint8_t>> positions_;
    uint64_t total_ = 0;
    uint64_t index_ = 0;

    void append_literal(uint8_t c)
    {
        if (positions_.size() >= 7)
            throw std::runtime_error("mask produces more than seven bytes");
        positions_.push_back(std::vector<uint8_t>(1, c));
    }

    void append_charset(const std::vector<uint8_t> &chars)
    {
        if (positions_.size() >= 7)
            throw std::runtime_error("mask produces more than seven bytes");
        if (chars.empty())
            throw std::runtime_error("empty mask character set");
        positions_.push_back(chars);
    }

    void build_positions(const char *pattern)
    {
        for (const char *p = pattern; *p; p++) {
            if (*p != '?' && *p != '\\') {
                append_literal((uint8_t)*p);
                continue;
            }

            if (*p == '\\') {
                if (p[1] == '\\' || p[1] == '?') {
                    append_literal((uint8_t)p[1]);
                    p++;
                    continue;
                }
                if (p[1] != 'x' || !isxdigit((unsigned char)p[2]) ||
                    !isxdigit((unsigned char)p[3]))
                    throw std::runtime_error(
                        "mask escape must be \\\\, \\? or \\xNN");
                char hex[3] = {p[2], p[3], 0};
                append_literal((uint8_t)strtoul(hex, NULL, 16));
                p += 3;
                continue;
            }

            /* *p == '?' */
            char token = p[1];
            if (token == 0)
                throw std::runtime_error("mask ends with a lone '?'");
            std::vector<uint8_t> chars;
            switch (token) {
            case '?':
                append_literal('?');
                break;
            case 'l':
                add_charset(chars, "abcdefghijklmnopqrstuvwxyz");
                append_charset(chars);
                break;
            case 'u':
                add_charset(chars, "ABCDEFGHIJKLMNOPQRSTUVWXYZ");
                append_charset(chars);
                break;
            case 'd':
                add_charset(chars, "0123456789");
                append_charset(chars);
                break;
            case 'a':
                add_charset(chars, "abcdefghijklmnopqrstuvwxyz0123456789");
                append_charset(chars);
                break;
            case 'A':
                add_charset(chars, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789");
                append_charset(chars);
                break;
            case 'm':
                add_charset(chars,
                    "abcdefghijklmnopqrstuvwxyz"
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "0123456789");
                append_charset(chars);
                break;
            case 'h':
                add_charset(chars, "0123456789abcdef");
                append_charset(chars);
                break;
            case 'H':
                add_charset(chars, "0123456789ABCDEF");
                append_charset(chars);
                break;
            case 'p':
                add_range(chars, 0x20, 0x7E);
                append_charset(chars);
                break;
            case 's':
                add_range(chars, 0x20, 0x2F);
                add_range(chars, 0x3A, 0x40);
                add_range(chars, 0x5B, 0x60);
                add_range(chars, 0x7B, 0x7E);
                append_charset(chars);
                break;
            case 'b':
                add_range(chars, 0x00, 0xFF);
                append_charset(chars);
                break;
            default:
                throw std::runtime_error(
                    "unknown mask token ?" + std::string(1, token));
            }
            p++;
        }

        if (positions_.size() != 7)
            throw std::runtime_error("mask must produce exactly seven bytes");
    }
};

static bool parse_hex_key(const std::string &line, uint8_t key[7])
{
    std::string s;
    for (size_t i = 0; i < line.size(); i++) {
        unsigned char c = (unsigned char)line[i];
        if (isspace(c) || c == ':' || c == '-')
            continue;
        s.push_back((char)c);
    }
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'))
        s.erase(0, 2);
    if (s.size() != 14)
        return false;

    for (int i = 0; i < 7; i++) {
        if (!isxdigit((unsigned char)s[i * 2]) ||
            !isxdigit((unsigned char)s[i * 2 + 1]))
            return false;
        char hex[3] = {s[i * 2], s[i * 2 + 1], 0};
        key[i] = (uint8_t)strtoul(hex, NULL, 16);
    }
    return true;
}

/* Read either raw seven-byte lines or hexadecimal lines.  Raw mode is for
 * generated password lists; hex mode is for arbitrary binary keys. */
class DictionarySource : public CandidateSource {
public:
    DictionarySource(const char *path, bool hex)
        : in_(path, std::ios::binary), hex_(hex)
    {
        if (!in_)
            throw std::runtime_error(std::string("cannot open ") + path);
    }

    bool next(uint8_t key[7]) override
    {
        std::string line;
        while (std::getline(in_, line)) {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();

            if (hex_) {
                if (parse_hex_key(line, key))
                    return true;
                skipped_++;
                continue;
            }

            if (line.size() == 7) {
                memcpy(key, line.data(), 7);
                return true;
            }
            skipped_++;
        }
        return false;
    }

    uint64_t skipped() const override { return skipped_; }

private:
    std::ifstream in_;
    bool hex_;
    uint64_t skipped_ = 0;
};

/* ------------------------------------------------------------------ */
/* Host-side pair-sum fibre generation                                */
/* ------------------------------------------------------------------ */

struct PairSumChoices {
    uint16_t sum;
    uint16_t count;
    uint32_t offset;
};

/* A fibre domain describes a Cartesian seven-byte keyspace without
 * materialising its keys.  Positions (0,6), (1,5) and (2,4) are grouped by
 * their exact integer sums; position 3 remains an explicit choice. */
struct FibreDomain {
    std::vector<uint16_t> pair_choices;
    std::vector<PairSumChoices> sums[3];
    std::vector<uint8_t> middle_bytes;
    uint64_t group_count = 0;
    uint64_t candidate_count = 0;
};

static uint64_t checked_product(uint64_t left, uint64_t right,
                                const char *description)
{
    if (right != 0 && left > UINT64_MAX / right)
        throw std::runtime_error(std::string(description) + " overflows 64 bits");
    return left * right;
}

static FibreDomain build_fibre_domain(
        const std::vector<std::vector<uint8_t>> &positions)
{
    if (positions.size() != 7)
        throw std::runtime_error("fibre domain requires seven key positions");

    FibreDomain domain;
    static const int first_position[3] = {0, 1, 2};
    static const int second_position[3] = {6, 5, 4};

    for (int pair = 0; pair < 3; pair++) {
        std::vector<uint16_t> buckets[511];
        const std::vector<uint8_t> &first =
            positions[(size_t)first_position[pair]];
        const std::vector<uint8_t> &second =
            positions[(size_t)second_position[pair]];

        for (uint8_t low : first) {
            for (uint8_t high : second) {
                unsigned sum = (unsigned)low + high;
                buckets[sum].push_back((uint16_t)(low | ((uint16_t)high << 8)));
            }
        }

        for (unsigned sum = 0; sum <= 510; sum++) {
            if (buckets[sum].empty())
                continue;
            if (buckets[sum].size() > UINT16_MAX)
                throw std::runtime_error("too many byte pairs for one sum");

            PairSumChoices choices;
            choices.sum = (uint16_t)sum;
            choices.count = (uint16_t)buckets[sum].size();
            choices.offset = (uint32_t)domain.pair_choices.size();
            domain.sums[pair].push_back(choices);
            domain.pair_choices.insert(domain.pair_choices.end(),
                                        buckets[sum].begin(), buckets[sum].end());
        }
    }

    domain.middle_bytes = positions[3];
    domain.group_count = domain.middle_bytes.size();
    for (int pair = 0; pair < 3; pair++)
        domain.group_count = checked_product(domain.group_count,
            domain.sums[pair].size(), "fibre group count");

    domain.candidate_count = 1;
    for (const std::vector<uint8_t> &position : positions)
        domain.candidate_count = checked_product(domain.candidate_count,
            position.size(), "fibre candidate count");
    return domain;
}

static std::vector<std::vector<uint8_t>> full_byte_positions()
{
    std::vector<std::vector<uint8_t>> positions(7);
    for (std::vector<uint8_t> &position : positions)
        add_range(position, 0x00, 0xFF);
    return positions;
}

static uint64_t canonical_group_number(uint16_t sum0, uint16_t sum1,
                                       uint16_t sum2, uint8_t middle)
{
    uint64_t group = sum0;
    group = group * 511 + sum1;
    group = group * 511 + sum2;
    return group * 256 + middle;
}

/* Stream bounded GPU work records from a logical range of fibre groups.
 * Logical group order follows the active sums in each domain; for the full
 * byte domain it is identical to canonical_group_number(). */
class FibreWorkSource {
public:
    FibreWorkSource(const FibreDomain &domain, uint64_t first_group,
                    uint64_t group_count)
        : domain_(domain), first_group_(first_group), group_(first_group),
          end_group_(0)
    {
        if (first_group > domain.group_count ||
            group_count > domain.group_count - first_group)
            throw std::runtime_error("fibre group range is outside the domain");
        end_group_ = first_group + group_count;
    }

    uint64_t completed_groups() const
    {
        return group_ - first_group_;
    }

    bool next(FibreWork *work, uint32_t maximum_candidates)
    {
        if (group_ >= end_group_ || maximum_candidates == 0)
            return false;

        uint64_t index = group_;
        size_t middle_index = (size_t)(index % domain_.middle_bytes.size());
        index /= domain_.middle_bytes.size();
        size_t sum2_index = (size_t)(index % domain_.sums[2].size());
        index /= domain_.sums[2].size();
        size_t sum1_index = (size_t)(index % domain_.sums[1].size());
        index /= domain_.sums[1].size();
        size_t sum0_index = (size_t)index;

        const PairSumChoices &sum0 = domain_.sums[0][sum0_index];
        const PairSumChoices &sum1 = domain_.sums[1][sum1_index];
        const PairSumChoices &sum2 = domain_.sums[2][sum2_index];
        uint8_t middle = domain_.middle_bytes[middle_index];
        uint32_t fibre_size = (uint32_t)sum0.count * sum1.count * sum2.count;

        uint32_t remaining = fibre_size - offset_;
        uint32_t count = std::min(remaining, maximum_candidates);
        count = std::min(count, (uint32_t)candidates_per_work);

        memset(work, 0, sizeof(*work));
        work->group = canonical_group_number(sum0.sum, sum1.sum, sum2.sum,
                                              middle);
        work->first_candidate = offset_;
        work->pair_offset[0] = sum0.offset;
        work->pair_offset[1] = sum1.offset;
        work->pair_offset[2] = sum2.offset;
        work->pair_count[0] = sum0.count;
        work->pair_count[1] = sum1.count;
        work->pair_count[2] = sum2.count;
        work->candidate_count = (uint16_t)count;
        work->middle_byte = middle;

        offset_ += count;
        if (offset_ == fibre_size) {
            offset_ = 0;
            group_++;
        }
        return true;
    }

private:
    enum : uint32_t { candidates_per_work = 4096 };

    const FibreDomain &domain_;
    uint64_t first_group_;
    uint64_t group_;
    uint64_t end_group_;
    uint32_t offset_ = 0;
};

/* ------------------------------------------------------------------ */
/* Host-side chunk runner                                             */
/* ------------------------------------------------------------------ */

struct SearchMatch {
    bool found = false;
    uint64_t index = 0;
    uint8_t key[7] = {0, 0, 0, 0, 0, 0, 0};
};

static void print_key(const uint8_t key[7])
{
    for (int i = 0; i < 7; i++)
        printf("%02X%c", key[i], i == 6 ? ' ' : ' ');
    putchar('"');
    for (int i = 0; i < 7; i++)
        putchar(isprint((unsigned char)key[i]) ? key[i] : '.');
    putchar('"');
}

static SearchMatch process_key_chunk(const uint8_t *host_keys, size_t count,
                                     uint64_t base, uint8_t *d_keys,
                                     uint64_t *d_match, uint64_t *d_found_index,
                                     uint8_t *d_found_key)
{
    SearchMatch result;
    if (count == 0)
        return result;

    die(cudaMemcpy(d_keys, host_keys, count * 8, cudaMemcpyHostToDevice),
        "memcpy keys");
    die(cudaMemset(d_match, 0, sizeof(uint64_t)), "clear match");
    die(cudaMemset(d_found_index, 0, sizeof(uint64_t)), "clear index");

    int threads = 256;
    uint64_t blocks = (count + threads - 1) / threads;
    keys_kernel<<<(unsigned)blocks, threads>>>(d_keys, (uint64_t)count, base,
                                               d_match, d_found_index,
                                               d_found_key);
    die(cudaGetLastError(), "keys_kernel");
    die(cudaDeviceSynchronize(), "sync keys");

    uint64_t match = 0;
    die(cudaMemcpy(&match, d_match, sizeof(match), cudaMemcpyDeviceToHost),
        "copy match");
    if (match) {
        result.found = true;
        die(cudaMemcpy(&result.index, d_found_index, sizeof(result.index),
                       cudaMemcpyDeviceToHost), "copy index");
        die(cudaMemcpy(result.key, d_found_key, sizeof(result.key),
                       cudaMemcpyDeviceToHost), "copy key");
    }
    return result;
}

static int search_source(CandidateSource &source, uint64_t limit,
                         const char *label, int show)
{
    const size_t chunk_capacity = 1u << 22;   /* 4,194,304 candidates */
    std::vector<uint8_t> host_keys(chunk_capacity * 8);
    uint8_t key[7];
    uint64_t tested = 0;

    if (show > 0) {
        for (int i = 0; i < show && source.next(key); i++) {
            print_key(key);
            printf("  #%llu\n", (unsigned long long)(tested + (uint64_t)i));
        }
        if (source.skipped())
            fprintf(stderr, "skipped %llu invalid dictionary lines\n",
                    (unsigned long long)source.skipped());
        return 0;
    }

    upload_expected_target();

    uint8_t *d_keys = NULL;
    uint64_t *d_match = NULL, *d_found_index = NULL;
    uint8_t *d_found_key = NULL;
    die(cudaMalloc(&d_keys, chunk_capacity * 8), "cudaMalloc keys");
    die(cudaMalloc(&d_match, sizeof(uint64_t)), "cudaMalloc match");
    die(cudaMalloc(&d_found_index, sizeof(uint64_t)), "cudaMalloc index");
    die(cudaMalloc(&d_found_key, 7), "cudaMalloc found key");

    uint64_t declared_total = source.total();
    if (limit != 0 && (declared_total == 0 || limit < declared_total))
        declared_total = limit;
    if (declared_total)
        printf("%s: %llu candidates\n", label,
               (unsigned long long)declared_total);
    else if (limit)
        printf("%s: candidates until EOF (limit %llu)\n", label,
               (unsigned long long)limit);
    else
        printf("%s: candidates until EOF (no limit)\n", label);

    auto start_time = std::chrono::steady_clock::now();
    SearchMatch match;

    while (limit == 0 || tested < limit) {
        size_t want = chunk_capacity;
        if (limit != 0 && limit - tested < want)
            want = (size_t)(limit - tested);

        size_t count = 0;
        while (count < want && source.next(key)) {
            memcpy(&host_keys[count * 8], key, 7);
            host_keys[count * 8 + 7] = 0;
            count++;
        }
        if (count == 0)
            break;

        match = process_key_chunk(host_keys.data(), count, tested, d_keys,
                                  d_match, d_found_index, d_found_key);
        tested += count;

        auto now = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(now - start_time).count();
        fprintf(stderr, "\rtested %llu, %.0f candidates/s",
                (unsigned long long)tested,
                sec > 0 ? (double)tested / sec : 0.0);

        if (match.found)
            break;
    }
    fprintf(stderr, "\n");

    auto end_time = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(end_time - start_time).count();
    printf("%s: %llu tested in %.3f s (%.0f candidates/s)\n", label,
           (unsigned long long)tested, sec,
           sec > 0 ? (double)tested / sec : 0.0);
    if (source.skipped())
        fprintf(stderr, "skipped %llu invalid dictionary lines\n",
                (unsigned long long)source.skipped());

    if (match.found) {
        printf("MATCH at index %llu (0x%llx): ",
               (unsigned long long)match.index,
               (unsigned long long)match.index);
        print_key(match.key);
        printf("\n");
    } else {
        printf("no match\n");
    }

    cudaFree(d_keys);
    cudaFree(d_match);
    cudaFree(d_found_index);
    cudaFree(d_found_key);
    return match.found ? 0 : 1;
}

enum class FibreKernel {
    scalar,
    word_bitsliced
};

static int search_fibres(const FibreDomain &domain, uint64_t first_group,
                         uint64_t group_count, uint64_t limit,
                         const char *label, bool benchmark,
                         FibreKernel kernel,
                         const keysearcher::CandidateCallback *candidate_callback = NULL,
                         const keysearcher::ProgressCallback *progress_callback = NULL,
                         keysearcher::SearchResult *search_result = NULL)
{
    const size_t work_capacity = 8192;
    const uint64_t candidates_per_launch = UINT64_C(1) << 22;
    std::vector<FibreWork> host_work;
    host_work.reserve(work_capacity);
    FibreWorkSource source(domain, first_group, group_count);

    FibreWork *device_work = NULL;
    uint16_t *device_pair_choices = NULL;
    uint64_t *device_match = NULL;
    FibreMatch *device_matches = NULL;
    std::vector<FibreMatch> host_matches(fibre_match_capacity);

    upload_expected_target();

    die(cudaMalloc(&device_work, work_capacity * sizeof(FibreWork)),
        "cudaMalloc fibre work");
    die(cudaMalloc(&device_pair_choices,
                   domain.pair_choices.size() * sizeof(uint16_t)),
        "cudaMalloc fibre pairs");
    die(cudaMalloc(&device_match, sizeof(uint64_t)),
        "cudaMalloc fibre match");
    die(cudaMalloc(&device_matches,
                   fibre_match_capacity * sizeof(FibreMatch)),
        "cudaMalloc fibre matches");

    die(cudaMemcpy(device_pair_choices, domain.pair_choices.data(),
                   domain.pair_choices.size() * sizeof(uint16_t),
                   cudaMemcpyHostToDevice), "copy fibre pairs");
    if (limit) {
        printf("%s: %llu groups, at most %llu candidates\n", label,
               (unsigned long long)group_count,
               (unsigned long long)limit);
    } else if (first_group == 0 && group_count == domain.group_count) {
        printf("%s: %llu groups, %llu candidates\n", label,
               (unsigned long long)group_count,
               (unsigned long long)domain.candidate_count);
    } else {
        printf("%s: %llu groups, all candidates in range\n", label,
               (unsigned long long)group_count);
    }

    uint64_t tested = 0;
    uint64_t total_matches = 0;
    auto start_time = std::chrono::steady_clock::now();

    while (limit == 0 || tested < limit) {
        host_work.clear();
        uint64_t launch_candidates = 0;

        while (host_work.size() < work_capacity &&
               launch_candidates < candidates_per_launch &&
               (limit == 0 || tested + launch_candidates < limit)) {
            uint64_t remaining_launch =
                candidates_per_launch - launch_candidates;
            uint64_t remaining_limit = limit == 0
                ? remaining_launch : limit - tested - launch_candidates;
            uint32_t maximum = (uint32_t)std::min(remaining_launch,
                                                   remaining_limit);
            FibreWork item;
            if (!source.next(&item, maximum))
                break;
            launch_candidates += item.candidate_count;
            host_work.push_back(item);
        }

        if (host_work.empty())
            break;

        die(cudaMemcpy(device_work, host_work.data(),
                       host_work.size() * sizeof(FibreWork),
                       cudaMemcpyHostToDevice), "copy fibre work");
        die(cudaMemset(device_match, 0, sizeof(uint64_t)),
            "clear fibre match count");

        const int prepare_threads = 256;
        uint64_t prepare_blocks =
            (host_work.size() + prepare_threads - 1) / prepare_threads;
        fibre_prepare_kernel<<<(unsigned)prepare_blocks, prepare_threads>>>(
            device_work, host_work.size(), device_pair_choices);
        die(cudaGetLastError(), "fibre_prepare_kernel");

        if (kernel == FibreKernel::word_bitsliced) {
            fibre_bitslice_search_kernel<<<
                (unsigned)host_work.size(), 128>>>(
                device_work, device_pair_choices, device_match, device_matches);
            die(cudaGetLastError(), "fibre_bitslice_search_kernel");
        } else {
            fibre_search_kernel<<<(unsigned)host_work.size(), 256>>>(
                device_work, device_pair_choices, device_match, device_matches);
            die(cudaGetLastError(), "fibre_search_kernel");
        }
        die(cudaDeviceSynchronize(), "sync fibre search");

        tested += launch_candidates;
        uint64_t launch_matches = 0;
        die(cudaMemcpy(&launch_matches, device_match, sizeof(launch_matches),
                       cudaMemcpyDeviceToHost), "copy fibre match");
        if (launch_matches > fibre_match_capacity)
            throw std::runtime_error(
                "CUDA match buffer exhausted; no candidate result is complete");
        if (launch_matches != 0) {
            die(cudaMemcpy(host_matches.data(), device_matches,
                           launch_matches * sizeof(FibreMatch),
                           cudaMemcpyDeviceToHost), "copy fibre matches");
            for (uint64_t index = 0; index < launch_matches; index++) {
                const FibreMatch &found = host_matches[index];
                printf("MATCH at group %llu, candidate %u: ",
                       (unsigned long long)found.group, found.candidate);
                print_key(found.key);
                printf("\n");
                if (candidate_callback != NULL && *candidate_callback) {
                    keysearcher::cmd05::Key key{};
                    keysearcher::cmd05::Output target{};
                    std::copy(found.key, found.key + key.size(), key.begin());
                    std::copy(host_expected, host_expected + target.size(),
                              target.begin());
                    if (!keysearcher::cmd05::verifies(key, target))
                        throw std::runtime_error(
                            "CUDA backend disagrees with reference verifier");
                    (*candidate_callback)(key);
                }
            }
            total_matches += launch_matches;
        }
        if (progress_callback != NULL && *progress_callback)
            (*progress_callback)(source.completed_groups());

        auto now = std::chrono::steady_clock::now();
        double seconds = std::chrono::duration<double>(now - start_time).count();
        fprintf(stderr, "\rtested %llu, %.0f candidates/s",
                (unsigned long long)tested,
                seconds > 0 ? (double)tested / seconds : 0.0);
    }
    fprintf(stderr, "\n");

    auto end_time = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end_time - start_time).count();
    printf("%s: %llu tested in %.3f s (%.0f candidates/s)\n", label,
           (unsigned long long)tested, seconds,
           seconds > 0 ? (double)tested / seconds : 0.0);

    if (total_matches == 0) {
        printf("no match\n");
    }

    cudaFree(device_work);
    cudaFree(device_pair_choices);
    cudaFree(device_match);
    cudaFree(device_matches);
    if (search_result != NULL)
        *search_result = {tested, total_matches};
    return benchmark ? 0 : (total_matches != 0 ? 0 : 1);
}

static int validate_fibres(uint64_t start, uint64_t count)
{
    uint64_t *device_mismatches = NULL;
    die(cudaMalloc(&device_mismatches, sizeof(uint64_t)),
        "cudaMalloc fibre mismatches");
    die(cudaMemset(device_mismatches, 0, sizeof(uint64_t)),
        "clear fibre mismatches");

    const int threads = 256;
    uint64_t blocks = (count + threads - 1) / threads;
    fibre_validate_kernel<<<(unsigned)blocks, threads>>>(start, count,
                                                         device_mismatches);
    die(cudaGetLastError(), "fibre_validate_kernel");
    die(cudaDeviceSynchronize(), "sync fibre validation");

    uint64_t mismatches = 0;
    die(cudaMemcpy(&mismatches, device_mismatches, sizeof(mismatches),
                   cudaMemcpyDeviceToHost), "copy fibre mismatches");
    cudaFree(device_mismatches);

    printf("fibre validation: start 0x%014llX, %llu candidates, "
           "%llu mismatches\n", (unsigned long long)start,
           (unsigned long long)count, (unsigned long long)mismatches);
    return mismatches == 0 ? 0 : 1;
}

static int validate_bitslice_fibres(uint64_t count)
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
    die(cudaMalloc(&device_work, host_work.size() * sizeof(FibreWork)),
        "cudaMalloc bitslice validation work");
    die(cudaMalloc(&device_pair_choices,
                   domain.pair_choices.size() * sizeof(uint16_t)),
        "cudaMalloc bitslice validation pairs");
    die(cudaMalloc(&device_mismatches, sizeof(uint64_t)),
        "cudaMalloc bitslice validation mismatches");

    die(cudaMemcpy(device_work, host_work.data(),
                   host_work.size() * sizeof(FibreWork),
                   cudaMemcpyHostToDevice),
        "copy bitslice validation work");
    die(cudaMemcpy(device_pair_choices, domain.pair_choices.data(),
                   domain.pair_choices.size() * sizeof(uint16_t),
                   cudaMemcpyHostToDevice),
        "copy bitslice validation pairs");
    die(cudaMemset(device_mismatches, 0, sizeof(uint64_t)),
        "clear bitslice validation mismatches");

    const int prepare_threads = 256;
    uint64_t prepare_blocks =
        (host_work.size() + prepare_threads - 1) / prepare_threads;
    fibre_prepare_kernel<<<(unsigned)prepare_blocks, prepare_threads>>>(
        device_work, host_work.size(), device_pair_choices);
    die(cudaGetLastError(), "bitslice validation prepare kernel");
    fibre_bitslice_validate_kernel<<<(unsigned)host_work.size(), 128>>>(
        device_work, device_pair_choices, device_mismatches);
    die(cudaGetLastError(), "fibre_bitslice_validate_kernel");
    die(cudaDeviceSynchronize(), "sync bitslice fibre validation");

    uint64_t mismatches = 0;
    die(cudaMemcpy(&mismatches, device_mismatches, sizeof(mismatches),
                   cudaMemcpyDeviceToHost),
        "copy bitslice validation mismatches");
    cudaFree(device_work);
    cudaFree(device_pair_choices);
    cudaFree(device_mismatches);

    printf("bitslice fibre validation: %llu candidates, %llu mismatches\n",
           (unsigned long long)count, (unsigned long long)mismatches);
    return mismatches == 0 ? 0 : 1;
}

static uint64_t parse_u64(const char *text, const char *description)
{
    if (text[0] == '\0' || text[0] == '-')
        throw std::runtime_error(std::string("bad ") + description);

    errno = 0;
    char *end = NULL;
    unsigned long long value = strtoull(text, &end, 0);
    if (errno == ERANGE || end == text || *end != '\0')
        throw std::runtime_error(std::string("bad ") + description);
    return (uint64_t)value;
}

static unsigned parse_hex_digit(char value)
{
    if (value >= '0' && value <= '9')
        return (unsigned)(value - '0');
    if (value >= 'a' && value <= 'f')
        return (unsigned)(value - 'a' + 10);
    if (value >= 'A' && value <= 'F')
        return (unsigned)(value - 'A' + 10);
    throw std::runtime_error("target must contain exactly 16 hexadecimal digits");
}

static void parse_target(const char *text)
{
    if (strlen(text) != 16)
        throw std::runtime_error("target must contain exactly 16 hexadecimal digits");
    for (unsigned byte = 0; byte < sizeof(host_expected); byte++) {
        host_expected[byte] = (uint8_t)(
            (parse_hex_digit(text[byte * 2]) << 4) |
            parse_hex_digit(text[byte * 2 + 1]));
    }
}

static void parse_limit_show(int argc, char **argv, int first,
                             uint64_t *limit, int *show)
{
    for (int i = first; i < argc; i++) {
        if (strcmp(argv[i], "--limit") == 0 && i + 1 < argc) {
            *limit = parse_u64(argv[++i], "--limit value");
        } else if (strcmp(argv[i], "--target") == 0 && i + 1 < argc) {
            parse_target(argv[++i]);
        } else if (strcmp(argv[i], "--show") == 0 && i + 1 < argc) {
            errno = 0;
            char *end = NULL;
            long value = strtol(argv[++i], &end, 0);
            if (errno == ERANGE || end == argv[i] || *end ||
                value < 0 || value > INT_MAX)
                throw std::runtime_error("bad --show value");
            *show = (int)value;
        } else {
            throw std::runtime_error("unknown option " + std::string(argv[i]));
        }
    }
}

#ifndef KEYSEARCHER_CUDA_LIBRARY

static int run_cli(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s --test k0..k6 | --bench N | --search START N\n"
                "       %s --fibre-bench N | --scalar-fibre-bench N\n"
                "       %s --fibre-validate N [START]\n"
                "       %s --bitslice-fibre-validate N\n"
                "       %s --fibre-search START_GROUP GROUPS [--limit N] "
                "[--target HEX16]\n"
                "       %s --scalar-fibre-search START_GROUP GROUPS "
                "[--limit N] [--target HEX16]\n"
                "       %s --keys FILE | --hex-keys FILE\n"
                "       %s --mask PATTERN [--limit N] [--show N]\n"
                "       %s --fibre-mask PATTERN [--limit N]\n"
                "       %s --scalar-fibre-mask PATTERN [--limit N]\n"
                "       %s --palindrome [--limit N] [--show N]\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0],
                argv[0], argv[0], argv[0], argv[0]);
        return 2;
    }

    if (strcmp(argv[1], "--test") == 0 && argc == 9) {
        uint8_t key[7], out[8];
        for (int i = 0; i < 7; i++)
            key[i] = (uint8_t)strtoul(argv[2 + i], NULL, 16);

        uint8_t *d_key, *d_out;
        die(cudaMalloc(&d_key, sizeof(key)), "cudaMalloc key");
        die(cudaMalloc(&d_out, sizeof(out)), "cudaMalloc out");
        die(cudaMemcpy(d_key, key, sizeof(key), cudaMemcpyHostToDevice), "memcpy key");
        test_kernel<<<1, 1>>>(d_key, d_out);
        die(cudaGetLastError(), "test_kernel");
        die(cudaDeviceSynchronize(), "sync test");
        die(cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost), "memcpy out");
        for (int i = 0; i < 8; i++)
            printf("%02X%c", out[i], i == 7 ? '\n' : ' ');
        cudaFree(d_key);
        cudaFree(d_out);
        return 0;
    }

    if (strcmp(argv[1], "--mask") == 0) {
        if (argc < 3) {
            fprintf(stderr, "usage: %s --mask PATTERN [--limit N] [--show N]\n",
                    argv[0]);
            return 2;
        }
        uint64_t limit = 0;
        int show = 0;
        try {
            MaskSource source(argv[2]);
            parse_limit_show(argc, argv, 3, &limit, &show);
            return search_source(source, limit, "mask", show);
        } catch (const std::exception &e) {
            fprintf(stderr, "mask: %s\n", e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--fibre-mask") == 0 ||
        strcmp(argv[1], "--scalar-fibre-mask") == 0) {
        FibreKernel kernel = strcmp(argv[1], "--fibre-mask") == 0
            ? FibreKernel::word_bitsliced : FibreKernel::scalar;
        if (argc < 3) {
            fprintf(stderr, "usage: %s %s PATTERN [--limit N]\n",
                    argv[0], argv[1]);
            return 2;
        }
        uint64_t limit = 0;
        int show = 0;
        try {
            MaskSource source(argv[2]);
            parse_limit_show(argc, argv, 3, &limit, &show);
            if (show != 0)
                throw std::runtime_error("--show is not supported in fibre order");
            FibreDomain domain = build_fibre_domain(source.positions());
            return search_fibres(domain, 0, domain.group_count, limit,
                                 kernel == FibreKernel::word_bitsliced
                                     ? "fibre-mask" : "scalar-fibre-mask",
                                 false, kernel);
        } catch (const std::exception &e) {
            fprintf(stderr, "%s: %s\n", argv[1] + 2, e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--palindrome") == 0) {
        uint64_t limit = 0;
        int show = 0;
        try {
            PalindromeSource source;
            parse_limit_show(argc, argv, 2, &limit, &show);
            return search_source(source, limit, "palindrome", show);
        } catch (const std::exception &e) {
            fprintf(stderr, "palindrome: %s\n", e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--keys") == 0 ||
        strcmp(argv[1], "--hex-keys") == 0) {
        if (argc < 3) {
            fprintf(stderr, "usage: %s %s FILE [--limit N] [--show N]\n",
                    argv[0], argv[1]);
            return 2;
        }
        bool hex = strcmp(argv[1], "--hex-keys") == 0;
        uint64_t limit = 0;
        int show = 0;
        try {
            DictionarySource source(argv[2], hex);
            parse_limit_show(argc, argv, 3, &limit, &show);
            return search_source(source, limit,
                                 hex ? "hex-keys" : "keys", show);
        } catch (const std::exception &e) {
            fprintf(stderr, "dictionary: %s\n", e.what());
            return 2;
        }
    }

    if ((strcmp(argv[1], "--bench") == 0 && argc == 3) ||
        (strcmp(argv[1], "--search") == 0 && argc == 4)) {
        uint64_t start = 0, n;
        if (strcmp(argv[1], "--bench") == 0) {
            n = strtoull(argv[2], NULL, 0);
        } else {
            start = strtoull(argv[2], NULL, 0);
            n = strtoull(argv[3], NULL, 0);
        }

        uint64_t *d_match, *d_tested;
        die(cudaMalloc(&d_match, sizeof(uint64_t)), "cudaMalloc match");
        die(cudaMalloc(&d_tested, sizeof(uint64_t)), "cudaMalloc tested");
        uint64_t zero = 0;
        die(cudaMemcpy(d_match, &zero, sizeof(zero), cudaMemcpyHostToDevice), "memcpy match");
        die(cudaMemcpy(d_tested, &zero, sizeof(zero), cudaMemcpyHostToDevice), "memcpy tested");

        int threads = 256;
        uint64_t blocks = (n + threads - 1) / threads;
        printf("candidates: %llu, blocks: %llu, threads: %d\n",
               (unsigned long long)n, (unsigned long long)blocks, threads);

        auto t0 = std::chrono::steady_clock::now();
        batch_kernel<<<(unsigned)blocks, threads>>>(start, n, d_match, d_tested);
        die(cudaGetLastError(), "batch_kernel");
        die(cudaDeviceSynchronize(), "sync batch");
        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        uint64_t match = 0, found = 0;
        die(cudaMemcpy(&match, d_match, sizeof(match), cudaMemcpyDeviceToHost), "memcpy match out");
        die(cudaMemcpy(&found, d_tested, sizeof(found), cudaMemcpyDeviceToHost), "memcpy tested out");

        printf("time: %.3f s, rate: %.0f candidates/s\n", sec, n / sec);
        if (match)
            printf("MATCH at counter %llu (0x%llx)\n",
                   (unsigned long long)found, (unsigned long long)found);
        else
            printf("no match\n");

        cudaFree(d_match);
        cudaFree(d_tested);
        return match ? 0 : 1;
    }

    if (strcmp(argv[1], "--fibre-validate") == 0 &&
        (argc == 3 || argc == 4)) {
        try {
            uint64_t count = parse_u64(argv[2], "fibre validation count");
            uint64_t start = argc == 4
                ? parse_u64(argv[3], "fibre validation start") : 0;
            if (count == 0)
                throw std::runtime_error(
                    "fibre validation count must be non-zero");
            if (start >= (UINT64_C(1) << 56) ||
                count > (UINT64_C(1) << 56) - start)
                throw std::runtime_error(
                    "fibre validation range exceeds 56 bits");
            return validate_fibres(start, count);
        } catch (const std::exception &e) {
            fprintf(stderr, "fibre-validate: %s\n", e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--bitslice-fibre-validate") == 0 && argc == 3) {
        try {
            uint64_t count = parse_u64(
                argv[2], "bitslice fibre validation count");
            return validate_bitslice_fibres(count);
        } catch (const std::exception &e) {
            fprintf(stderr, "bitslice-fibre-validate: %s\n", e.what());
            return 2;
        }
    }

    if ((strcmp(argv[1], "--fibre-bench") == 0 ||
         strcmp(argv[1], "--scalar-fibre-bench") == 0) && argc == 3) {
        FibreKernel kernel = strcmp(argv[1], "--fibre-bench") == 0
            ? FibreKernel::word_bitsliced : FibreKernel::scalar;
        try {
            uint64_t count = parse_u64(argv[2], "fibre benchmark count");
            if (count == 0)
                throw std::runtime_error(
                    "fibre benchmark count must be non-zero");
            FibreDomain domain = build_fibre_domain(full_byte_positions());
            uint64_t first_group = canonical_group_number(255, 255, 255, 0);
            return search_fibres(domain, first_group,
                                 domain.group_count - first_group, count,
                                 kernel == FibreKernel::word_bitsliced
                                     ? "fibre-bench" : "scalar-fibre-bench",
                                 true, kernel);
        } catch (const std::exception &e) {
            fprintf(stderr, "%s: %s\n", argv[1] + 2, e.what());
            return 2;
        }
    }

    if (strcmp(argv[1], "--fibre-search") == 0 ||
        strcmp(argv[1], "--scalar-fibre-search") == 0) {
        FibreKernel kernel = strcmp(argv[1], "--fibre-search") == 0
            ? FibreKernel::word_bitsliced : FibreKernel::scalar;
        if (argc < 4) {
            fprintf(stderr,
                    "usage: %s --fibre-search START_GROUP GROUPS [--limit N] "
                    "[--target HEX16]\n",
                    argv[0]);
            return 2;
        }
        uint64_t limit = 0;
        int show = 0;
        try {
            uint64_t first_group =
                parse_u64(argv[2], "first fibre group");
            uint64_t group_count =
                parse_u64(argv[3], "fibre group count");
            parse_limit_show(argc, argv, 4, &limit, &show);
            if (show != 0)
                throw std::runtime_error("--show is not supported in fibre order");
            FibreDomain domain = build_fibre_domain(full_byte_positions());
            return search_fibres(domain, first_group, group_count, limit,
                                 kernel == FibreKernel::word_bitsliced
                                     ? "fibre-search" : "scalar-fibre-search",
                                 false, kernel);
        } catch (const std::exception &e) {
            fprintf(stderr, "%s: %s\n", argv[1] + 2, e.what());
            return 2;
        }
    }

    fprintf(stderr, "bad arguments\n");
    return 2;
}

int main(int argc, char **argv)
{
    try {
        return run_cli(argc, argv);
    } catch (const std::exception &error) {
        fprintf(stderr, "keysearcher_cuda_fibre: %s\n", error.what());
        return 1;
    }
}

#else

namespace keysearcher {
namespace {

class CudaBackend final : public SearchBackend {
public:
    explicit CudaBackend(unsigned device_index)
        : device_index_(device_index), domain_(build_fibre_domain(full_byte_positions()))
    {
        die(cudaSetDevice(static_cast<int>(device_index_)), "select CUDA device");
        cudaDeviceProp properties{};
        die(cudaGetDeviceProperties(&properties, static_cast<int>(device_index_)),
            "inspect selected CUDA device");
        configuration_fingerprint_ = "cuda-word-bitsliced-v1." +
                                     std::to_string(properties.major) + "." +
                                     std::to_string(properties.minor);
    }

    std::string_view kind() const noexcept override
    {
        return "cuda";
    }

    std::string_view backend_version() const noexcept override
    {
        return "cuda-word-bitsliced-v1";
    }

    std::string_view configuration_fingerprint() const noexcept override
    {
        return configuration_fingerprint_;
    }

    std::uint64_t benchmark() const override
    {
        /* Qualify sustained assignment throughput rather than CUDA context
         * startup. The 100-million-candidate interval matches the optimization
         * report methodology and amortizes per-search allocation overhead. */
        constexpr std::uint64_t benchmark_candidates = UINT64_C(100000000);
        const cmd05::Output impossible_target = {
            0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
        };
        std::copy(impossible_target.begin(), impossible_target.end(), host_expected);
        const std::uint64_t first_group = canonical_group_number(255, 255, 255, 0);
        SearchResult result{};
        die(cudaFree(NULL), "initialize CUDA context");
        const auto start = std::chrono::steady_clock::now();
        search_fibres(domain_, first_group, domain_.group_count - first_group,
                      benchmark_candidates, "cuda-benchmark", true,
                      FibreKernel::word_bitsliced, NULL, NULL, &result);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const auto nanoseconds =
            std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        if (nanoseconds <= 0)
            throw std::runtime_error("CUDA benchmark clock did not advance");
        const std::uint64_t rate =
            result.candidates_tested * UINT64_C(1000000000) /
            static_cast<std::uint64_t>(nanoseconds);
        return rate == 0 ? 1 : rate;
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback) const override
    {
        if (end_group < first_group || end_group > domain_.group_count)
            throw std::out_of_range("CUDA search fibre interval is invalid");
        std::copy(target.begin(), target.end(), host_expected);
        SearchResult result{};
        search_fibres(domain_, first_group, end_group - first_group, 0,
                      "cuda-search", false, FibreKernel::word_bitsliced,
                      &candidate_callback, &progress_callback, &result);
        return result;
    }

private:
    unsigned device_index_;
    FibreDomain domain_;
    std::string configuration_fingerprint_;
};

}  // namespace

namespace {

std::string cuda_uuid(const cudaUUID_t& uuid)
{
    static constexpr char hex[] = "0123456789abcdef";
    std::string text;
    text.reserve(32U);
    for (const char byte : uuid.bytes) {
        const unsigned value = static_cast<unsigned>(
            static_cast<unsigned char>(byte));
        text.push_back(hex[value >> 4U]);
        text.push_back(hex[value & 0x0FU]);
    }
    return text;
}

}  // namespace

CudaDiscoveryResult discover_cuda_devices_native()
{
    CudaDiscoveryResult result;
    int count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&count);
    if (count_status == cudaErrorNoDevice) {
        return result;
    }
    if (count_status != cudaSuccess) {
        result.warnings.push_back(
            std::string("CUDA discovery unavailable: ") +
            cudaGetErrorString(count_status));
        (void)cudaGetLastError();
        return result;
    }
    for (int index = 0; index < count; ++index) {
        cudaDeviceProp properties{};
        const cudaError_t status = cudaGetDeviceProperties(&properties, index);
        if (status != cudaSuccess) {
            result.warnings.push_back(
                "CUDA device " + std::to_string(index) +
                " could not be inspected: " + cudaGetErrorString(status));
            (void)cudaGetLastError();
            continue;
        }
        result.devices.push_back(CudaDeviceInfo{
            static_cast<unsigned>(index),
            "cuda-" + cuda_uuid(properties.uuid),
            properties.name,
            properties.major,
            properties.minor,
        });
    }
    return result;
}

std::unique_ptr<SearchBackend> make_cuda_backend_native(unsigned device_index)
{
    return std::make_unique<CudaBackend>(device_index);
}

}  // namespace keysearcher

#endif
