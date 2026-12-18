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
#define KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2 UINT32_C(2)
#define KEYSEARCHER_GPU_PERFORMANCE_VARIANT_ID_CAPACITY 64U
#define KEYSEARCHER_GPU_PERFORMANCE_VARIANT_NAME_CAPACITY 128U
#define KEYSEARCHER_GPU_PERFORMANCE_ARCHITECTURE_CAPACITY 64U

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

/* Optional resource fields let an offline capture explain a performance
 * result without requiring the operator to install vendor profiling tools.
 * Values describe the selected device code and launch geometry, not a
 * theoretical source-level kernel. */
#define KEYSEARCHER_GPU_RESOURCE_ARCHITECTURE UINT32_C(1)
#define KEYSEARCHER_GPU_RESOURCE_RUNTIME_VERSION UINT32_C(2)
#define KEYSEARCHER_GPU_RESOURCE_DRIVER_VERSION UINT32_C(4)
#define KEYSEARCHER_GPU_RESOURCE_COMPUTE_UNITS UINT32_C(8)
#define KEYSEARCHER_GPU_RESOURCE_WAVEFRONT_SIZE UINT32_C(16)
#define KEYSEARCHER_GPU_RESOURCE_REGISTERS UINT32_C(32)
#define KEYSEARCHER_GPU_RESOURCE_PRIVATE_MEMORY UINT32_C(64)
#define KEYSEARCHER_GPU_RESOURCE_STATIC_SHARED_MEMORY UINT32_C(128)
#define KEYSEARCHER_GPU_RESOURCE_DYNAMIC_SHARED_MEMORY UINT32_C(256)
#define KEYSEARCHER_GPU_RESOURCE_MAXIMUM_THREADS UINT32_C(512)
#define KEYSEARCHER_GPU_RESOURCE_ACTIVE_WORK_GROUPS UINT32_C(1024)
#define KEYSEARCHER_GPU_RESOURCE_BENCHMARK_WORKLOAD UINT32_C(2048)

typedef struct keysearcher_gpu_performance_resources_v2 {
    uint32_t struct_size;
    uint32_t available_fields;
    char architecture[KEYSEARCHER_GPU_PERFORMANCE_ARCHITECTURE_CAPACITY];
    uint32_t runtime_version;
    uint32_t driver_version;
    uint32_t compute_unit_count;
    uint32_t wavefront_size;
    uint32_t registers_per_work_item;
    uint64_t private_memory_bytes_per_work_item;
    uint64_t static_shared_memory_bytes_per_work_group;
    uint64_t dynamic_shared_memory_bytes_per_work_group;
    uint32_t maximum_threads_per_work_group;
    uint32_t maximum_active_work_groups_per_compute_unit;
    uint64_t benchmark_candidates;
    uint32_t benchmark_work_records;
    uint32_t benchmark_launches;
} keysearcher_gpu_performance_resources_v2;

#define KEYSEARCHER_GPU_PERFORMANCE_SAMPLE_DEVICE_TIME UINT32_C(1)

typedef struct keysearcher_gpu_performance_sample_v2 {
    uint32_t struct_size;
    uint32_t available_fields;
    uint64_t candidates_tested;
    uint64_t wall_time_nanoseconds;
    uint64_t device_time_nanoseconds;
    uint32_t launch_count;
} keysearcher_gpu_performance_sample_v2;

/* ABI v2 preserves the v1 enumeration and construction contract, then adds
 * optional evidence queries for the returned variant device. */
typedef struct keysearcher_gpu_performance_provider_v2 {
    uint32_t struct_size;
    uint32_t abi_version;
    keysearcher_gpu_status (*enumerate_variant)(
        uint32_t provider_device_index, uint32_t ordinal,
        keysearcher_gpu_performance_variant_v1* variant,
        char* error, size_t error_capacity);
    keysearcher_gpu_status (*create_variant_device)(
        uint32_t provider_device_index, const char* variant_id,
        void** device_handle, char* error, size_t error_capacity);
    keysearcher_gpu_status (*describe_variant)(
        uint32_t provider_device_index, const char* variant_id,
        keysearcher_gpu_performance_resources_v2* resources,
        char* error, size_t error_capacity);
    keysearcher_gpu_status (*benchmark_variant)(
        void* device_handle, keysearcher_gpu_performance_sample_v2* sample,
        char* error, size_t error_capacity);
} keysearcher_gpu_performance_provider_v2;

/* Providers which support experiments export this symbol in addition to
 * keysearcher_gpu_provider_query. Its absence means production-only capture. */
keysearcher_gpu_status keysearcher_gpu_performance_provider_query(
    uint32_t requested_abi,
    void* provider,
    size_t table_size, char* error, size_t error_capacity);

#ifdef __cplusplus
}
#endif

#endif
