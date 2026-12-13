/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Authoritative constants for the CPU CMD $05 verifier backends.
 *
 * Both the candidate-lane AVX2 reference and the word-bitsliced AVX2 search
 * consume these definitions.  Keeping the recovered nonlinear-function
 * polynomials, S-box truth tables and cipher schedule here prevents the two
 * independently implemented cores from drifting apart.
 */

#ifndef CPU_CMD05_CONSTANTS_H
#define CPU_CMD05_CONSTANTS_H

#include <stdint.h>

#define CMD05_GALOIS_A    UINT32_C(0x8806A731)
#define CMD05_GALOIS_B    UINT32_C(0x82608EDB)
#define CMD05_GALOIS_ALT  UINT32_C(0x87E117C3)

#define CMD05_SBOX1       UINT64_C(0xDE21F58480BF0B76)
#define CMD05_SBOX2       UINT64_C(0x4E8D36B867946279)
#define CMD05_SBOX3       UINT64_C(0xD089BE5A3DCB5027)
#define CMD05_SBOX4       UINT64_C(0xC731CE5272B806CF)
#define CMD05_SBOX5_OUT   UINT64_C(0xBF7CC80120916E7F)
#define CMD05_SBOX5_FB    UINT64_C(0x89F16F487662067E)

#define CMD05_ROUND_COUNT 24
#define CMD05_SLOW_BIT 62

inline constexpr uint8_t cmd05_round_key[CMD05_ROUND_COUNT] = {
    1, 6, 2, 5, 1, 4, 0, 3, 6, 4, 0, 2,
    1, 0, 2, 5, 1, 3, 4, 3, 6, 5, 5, 2
};

inline constexpr uint8_t cmd05_round_mode[CMD05_ROUND_COUNT] = {
    0xE1, 0x04, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0xE1
};

#endif
