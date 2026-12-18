/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host-side adapter from the versioned C GPU-provider ABI to the worker's C++
 * SearchBackend contract. It validates provider evidence, owns opaque handles
 * and prevents exceptions from crossing callback boundaries.
 */
#ifndef KEYSEARCHER_GPU_PROVIDER_ADAPTER_HPP
#define KEYSEARCHER_GPU_PROVIDER_ADAPTER_HPP

#include <keysearcher/gpu_provider.h>
#include <keysearcher/gpu_performance_provider.h>
#include <keysearcher/search_backend.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher {

struct ProviderDeviceInfo {
    unsigned device_index;
    std::string stable_id;
    std::string display_name;
    unsigned compute_major;
    unsigned compute_minor;
};

struct ProviderDiscoveryResult {
    std::vector<ProviderDeviceInfo> devices;
    std::vector<std::string> warnings;
};

struct GpuPerformanceVariant {
    std::string id;
    std::string display_name;
    unsigned work_group_size;
    bool production;
    struct Resources {
        std::optional<std::string> architecture;
        std::optional<unsigned> runtime_version;
        std::optional<unsigned> driver_version;
        std::optional<unsigned> compute_unit_count;
        std::optional<unsigned> wavefront_size;
        std::optional<unsigned> registers_per_work_item;
        std::optional<std::uint64_t> private_memory_bytes_per_work_item;
        std::optional<std::uint64_t> static_shared_memory_bytes_per_work_group;
        std::optional<std::uint64_t> dynamic_shared_memory_bytes_per_work_group;
        std::optional<unsigned> maximum_threads_per_work_group;
        std::optional<unsigned> maximum_active_work_groups_per_compute_unit;
        std::optional<std::uint64_t> benchmark_candidates;
        std::optional<unsigned> benchmark_work_records;
        std::optional<unsigned> benchmark_launches;
    } resources;
};

struct GpuPerformanceSample {
    std::uint64_t candidates_per_second;
    std::optional<std::uint64_t> candidates_tested;
    std::optional<std::uint64_t> wall_time_nanoseconds;
    std::optional<std::uint64_t> device_time_nanoseconds;
    std::optional<unsigned> launch_count;
};

/* Performance capture needs the ordinary correctness/search contract plus an
 * optional provider-native timing sample. Campaign construction continues to
 * consume only SearchBackend and therefore cannot select experiments. */
class GpuPerformanceBackend : public SearchBackend {
public:
    virtual GpuPerformanceSample capture_performance_sample() const = 0;
};

/* A provider table does not own the code containing its function pointers.
 * Dynamic providers attach their shared-library lifetime here so backends may
 * safely outlive discovery and registry objects. Built-in providers leave the
 * lifetime empty. */
struct GpuProviderInstance {
    keysearcher_gpu_provider_v2 table;
    std::optional<keysearcher_gpu_performance_provider_v2> performance;
    std::shared_ptr<void> library_lifetime;
};

void validate_gpu_provider(const keysearcher_gpu_provider_v2& provider);

ProviderDiscoveryResult discover_provider_devices(
    const keysearcher_gpu_provider_v2& provider);
ProviderDiscoveryResult discover_provider_devices(
    const GpuProviderInstance& provider);

std::vector<GpuPerformanceVariant> discover_gpu_performance_variants(
    const GpuProviderInstance& provider, unsigned device_index);

std::unique_ptr<GpuPerformanceBackend> make_provider_backend(
    const keysearcher_gpu_provider_v2& provider, unsigned device_index,
    unsigned duty_cycle_percent = 100U);
std::unique_ptr<GpuPerformanceBackend> make_provider_backend(
    const GpuProviderInstance& provider, unsigned device_index,
    unsigned duty_cycle_percent = 100U);
std::unique_ptr<GpuPerformanceBackend> make_provider_performance_backend(
    const GpuProviderInstance& provider, unsigned device_index,
    std::string_view variant_id);

}  // namespace keysearcher

#endif
