/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Versioned C ABI between the worker and optional GPU provider libraries.
 * Providers own device handles and all vendor-runtime objects. The worker owns
 * request, result, callback and error-buffer storage. No C++ object, exception,
 * allocation ownership or vendor type crosses this boundary.
 */
#ifndef KEYSEARCHER_GPU_PROVIDER_H
#define KEYSEARCHER_GPU_PROVIDER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KEYSEARCHER_GPU_PROVIDER_ABI_V2 UINT32_C(2)
#define KEYSEARCHER_GPU_STABLE_ID_CAPACITY 64U
#define KEYSEARCHER_GPU_DISPLAY_NAME_CAPACITY 128U
#define KEYSEARCHER_GPU_VERSION_CAPACITY 64U

/* Fixed-width status values avoid compiler enum-size options becoming part of
 * the ABI. */
typedef int32_t keysearcher_gpu_status;
#define KEYSEARCHER_GPU_STATUS_OK INT32_C(0)
#define KEYSEARCHER_GPU_STATUS_END INT32_C(1)
#define KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT INT32_C(2)
#define KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR INT32_C(3)
#define KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR INT32_C(4)

typedef struct keysearcher_gpu_device_info_v1 {
    uint32_t struct_size;
    uint32_t provider_device_index;
    char stable_id[KEYSEARCHER_GPU_STABLE_ID_CAPACITY];
    char display_name[KEYSEARCHER_GPU_DISPLAY_NAME_CAPACITY];
    uint32_t compute_major;
    uint32_t compute_minor;
} keysearcher_gpu_device_info_v1;

typedef struct keysearcher_gpu_search_request_v1 {
    uint32_t struct_size;
    /* Half-open canonical fibre-group interval [first_group, end_group). */
    uint64_t first_group;
    uint64_t end_group;
    uint8_t target[8];
} keysearcher_gpu_search_request_v1;

typedef struct keysearcher_gpu_search_result_v1 {
    uint32_t struct_size;
    uint64_t candidates_tested;
    uint64_t candidates_found;
} keysearcher_gpu_search_result_v1;

typedef keysearcher_gpu_status (*keysearcher_gpu_candidate_callback_v1)(
    void* context, const uint8_t candidate[7]);
typedef keysearcher_gpu_status (*keysearcher_gpu_progress_callback_v1)(
    void* context, uint64_t groups_completed);
typedef keysearcher_gpu_status (*keysearcher_gpu_batch_callback_v2)(
    void* context);

typedef struct keysearcher_gpu_callbacks_v2 {
    uint32_t struct_size;
    void* context;
    /* candidate is required. progress and batch_complete may be NULL. Progress
     * records only complete fibre groups; batch_complete is a non-durable
     * control boundary after synchronized device work and result validation. */
    keysearcher_gpu_candidate_callback_v1 candidate;
    keysearcher_gpu_progress_callback_v1 progress;
    keysearcher_gpu_batch_callback_v2 batch_complete;
} keysearcher_gpu_callbacks_v2;

#define KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE UINT32_C(1)
#define KEYSEARCHER_GPU_TELEMETRY_POWER UINT32_C(2)
#define KEYSEARCHER_GPU_TELEMETRY_UTILIZATION UINT32_C(4)

typedef struct keysearcher_gpu_telemetry_v2 {
    uint32_t struct_size;
    uint32_t available_fields;
    int32_t temperature_millidegrees_celsius;
    uint64_t power_milliwatts;
    uint32_t utilization_permille;
} keysearcher_gpu_telemetry_v2;

typedef struct keysearcher_gpu_provider_v2 {
    uint32_t struct_size;
    uint32_t abi_version;
    /* NUL-terminated static storage valid for the provider's loaded lifetime. */
    const char* provider_name;
    const char* provider_version;

    keysearcher_gpu_status (*enumerate_device)(
        uint32_t ordinal, keysearcher_gpu_device_info_v1* device,
        char* error, size_t error_capacity);
    keysearcher_gpu_status (*create_device)(
        uint32_t provider_device_index, void** device_handle,
        char* error, size_t error_capacity);
    void (*destroy_device)(void* device_handle);
    /* Return a server-visible result-compatibility class. It may include
     * algorithm/build version, runtime compatibility, device architecture and
     * launch geometry. It must not include or hash a device UUID, PCI address,
     * serial number, hostname, local stable ID or other unique hardware/host
     * identifier. Hashing a unique identifier does not anonymize it. */
    keysearcher_gpu_status (*configuration_fingerprint)(
        void* device_handle, char* fingerprint, size_t fingerprint_capacity,
        char* error, size_t error_capacity);
    keysearcher_gpu_status (*benchmark)(
        void* device_handle, uint64_t* candidates_per_second,
        char* error, size_t error_capacity);
    keysearcher_gpu_status (*search)(
        void* device_handle, const keysearcher_gpu_search_request_v1* request,
        const keysearcher_gpu_callbacks_v2* callbacks,
        keysearcher_gpu_search_result_v1* result,
        char* error, size_t error_capacity);
    /* Return END when the provider or device exposes no telemetry. Individual
     * fields remain optional and are identified by available_fields. */
    keysearcher_gpu_status (*telemetry)(
        void* device_handle, keysearcher_gpu_telemetry_v2* telemetry,
        char* error, size_t error_capacity);
} keysearcher_gpu_provider_v2;

/* Every provider shared library exports this exact symbol. On failure, provider
 * operations write a NUL-terminated diagnostic when error_capacity is nonzero.
 * The provider fills
 * the caller-owned table only when requested_abi is supported and table_size is
 * large enough for that ABI. */
keysearcher_gpu_status keysearcher_gpu_provider_query(
    uint32_t requested_abi, keysearcher_gpu_provider_v2* provider,
    size_t table_size, char* error, size_t error_capacity);

#ifdef __cplusplus
}
#endif

#endif
