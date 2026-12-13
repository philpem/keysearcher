/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Scalar CUDA implementation of the CMD05 transform. The production fibre
 * kernel and the diagnostic kernels include this file so they can compare the
 * optimized representation with the same straightforward device algorithm.
 * Constants and state transitions match src/cmd05.cpp and src/nlf.cpp.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>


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

static __device__ __constant__ uint8_t round_key[24] = {
    1, 6, 2, 5, 1, 4, 0, 3, 6, 4, 0, 2, 1, 0, 2, 5,
    1, 3, 4, 3, 6, 5, 5, 2
};

static __device__ __constant__ uint8_t round_mode[24] = {
    0xE1, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0xE1
};

/* Each including CUDA translation unit owns this constant-memory target.
 * Search launch code must upload its target in the selected device context. */
static __device__ __constant__ uint8_t expected[8] = {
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

/* Total nonlinear-function clocks selected by each CMD05 round mode. */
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
