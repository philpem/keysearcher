/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Stable C ABI for embedding the canonical CMD05 reference in the control plane.
 * Fixed-size structs make binary lengths part of the type and avoid passing
 * unchecked buffer sizes across the language boundary.
 */
#ifndef KEYSEARCHER_CMD05_C_H
#define KEYSEARCHER_CMD05_C_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct keysearcher_cmd05_key {
    uint8_t bytes[7];
};

struct keysearcher_cmd05_output {
    uint8_t bytes[8];
};

enum keysearcher_status {
    KEYSEARCHER_STATUS_OK = 0,
    KEYSEARCHER_STATUS_NULL_ARGUMENT = 1,
    KEYSEARCHER_STATUS_OUT_OF_RANGE = 2,
    KEYSEARCHER_STATUS_INTERNAL_ERROR = 3,
};

int keysearcher_cmd05_transform(
    const struct keysearcher_cmd05_key *key,
    struct keysearcher_cmd05_output *output);

int keysearcher_cmd05_verifies(
    const struct keysearcher_cmd05_key *key,
    const struct keysearcher_cmd05_output *target,
    int *matches);

int keysearcher_cmd05_encode_fibre_group(
    const struct keysearcher_cmd05_key *key,
    uint64_t *group);

int keysearcher_cmd05_fibre_size(uint64_t group, uint32_t *candidate_count);

int keysearcher_cmd05_candidate_prefix(uint64_t group, uint64_t *candidate_count);

#ifdef __cplusplus
}
#endif

#endif
