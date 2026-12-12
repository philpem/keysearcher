/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * C interface to the AVX2 word-bitsliced CMD $05 verifier.
 */

#ifndef CPU_CMD05_BITSLICE_H
#define CPU_CMD05_BITSLICE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    CMD05_KEY_BYTES = 7,
    CMD05_BITSLICE_CANDIDATES = 256,
    CMD05_BITSLICE_NO_MATCH = -1
};

/*
 * Verify between one and 256 keys which share first_round_output.
 *
 * keys contains candidate_count tightly packed seven-byte keys.  The return
 * value is the lowest matching candidate index, or CMD05_BITSLICE_NO_MATCH.
 * The caller owns candidate generation and must pass a non-zero count no
 * greater than CMD05_BITSLICE_CANDIDATES. target is the campaign's complete
 * eight-byte CMD05 comparison value.
 */
int cmd05_bitslice_verify_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES],
    unsigned candidate_count,
    uint8_t first_round_output,
    const uint8_t target[8]);

/*
 * Complete rounds 22 through 0 without early rejection.
 *
 * This independent-output interface exists for regression testing the
 * bitsliced core against the candidate-lane reference.  output must provide
 * candidate_count eight-byte records.  Returns zero on success or -1 for an
 * invalid candidate count.
 */
int cmd05_bitslice_decrypt_after_first_round(
    const uint8_t keys[][CMD05_KEY_BYTES],
    unsigned candidate_count,
    uint8_t first_round_output,
    uint8_t output[][8]);

#ifdef __cplusplus
}
#endif

#endif
