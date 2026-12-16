/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Optional performance-experiment ABI for GPU providers. The ordinary GPU
 * provider ABI remains the production search contract. Providers exporting
 * this companion interface may construct named experimental backends which
 * the worker subjects to the same correctness qualification as production
 * before collecting timings. No experiment is selected during campaign work.
 */
#ifndef KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_H
#define KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_H

#include <keysearcher/gpu_provider.h>

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 UINT32_C(1)
#define KEYSEARCHER_GPU_PERFORMANCE_VARIANT_ID_CAPACITY 64U
#define KEYSEARCHER_GPU_PERFORMANCE_VARIANT_NAME_CAPACITY 128U

#define KEYSEARCHER_GPU_PERFORMANCE_VARIANT_PRODUCTION UINT32_C(1)

typedef struct keysearcher_gpu_performance_variant_v1 {
    uint32_t struct_size;
    uint32_t flags;
    char id[KEYSEARCHER_GPU_PERFORMANCE_VARIANT_ID_CAPACITY];
    char display_name[KEYSEARCHER_GPU_PERFORMANCE_VARIANT_NAME_CAPACITY];
    uint32_t work_group_size;
} keysearcher_gpu_performance_variant_v1;

typedef struct keysearcher_gpu_performance_provider_v1 {
    uint32_t struct_size;
    uint32_t abi_version;

    /* Enumerate variants valid for one provider device. Return END after the
     * last entry. IDs and names describe implementation choices, never a
     * physical adapter or host. Exactly one entry must carry PRODUCTION. */
    keysearcher_gpu_status (*enumerate_variant)(
        uint32_t provider_device_index, uint32_t ordinal,
        keysearcher_gpu_performance_variant_v1* variant,
        char* error, size_t error_capacity);

    /* Construct a provider-owned handle implementing the named variant. The
     * ordinary provider table owns all subsequent fingerprint, benchmark,
     * search, telemetry and destruction operations for this handle. */
    keysearcher_gpu_status (*create_variant_device)(
        uint32_t provider_device_index, const char* variant_id,
        void** device_handle, char* error, size_t error_capacity);
} keysearcher_gpu_performance_provider_v1;

/* Providers which support experiments export this symbol in addition to
 * keysearcher_gpu_provider_query. Its absence means production-only capture. */
keysearcher_gpu_status keysearcher_gpu_performance_provider_query(
    uint32_t requested_abi,
    keysearcher_gpu_performance_provider_v1* provider,
    size_t table_size, char* error, size_t error_capacity);

#ifdef __cplusplus
}
#endif

#endif
