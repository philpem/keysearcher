/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Intel Level Zero discovery and SYCL search engine.
 *
 * Architecture:
 * - The host prepares bounded canonical fibre work records via the shared
 *   gpu::FibreBatchPreparer (caching round 23 per canonical group across
 *   records and batches).
 * - Device buffers (work records, counters, round-7 survivors, and matches)
 *   are allocated once per backend instance to avoid per-search USM churn.
 * - The production kernel evaluates rounds 22..7 using the 59-gate composite
 *   S-box networks (via src/gpu/portable_ternary.hpp) and emits compact
 *   16-byte gpu::Round7Survivor records for the ~1/256 candidates matching
 *   target[7]. A second compact kernel verifies survivors through rounds 6..0
 *   using gpu::scalar_verify_rounds6_to_0(), eliminating SIMD16 round-6
 *   divergence in the hot kernel. Both kernels and the 8-byte counter copy
 *   execute on one in-order queue with a single host wait() per batch; if an
 *   adversarial target ever overflows the survivor buffer, the host falls back
 *   to an inline full-round kernel so candidate reporting stays exact.
 * - The host independently re-validates every returned match against the
 *   portable CPU reference before publishing it to callbacks.
 */
#include "engine.hpp"

#include "bitslice_device.hpp"
#include "esimd_kernel.hpp"
#include "fingerprint.hpp"
#include "result_validation.hpp"
#include "../../src/cpu_cmd05_constants.h"
#include "../../src/gpu/execution_profiles.hpp"
#include "../../src/gpu/fibre_batch_prep.hpp"
#include "../../src/gpu/fibre_schedule.hpp"

#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace keysearcher::sycl_provider {
namespace {

constexpr std::uint32_t kIntelVendorId = 0x8086U;
constexpr std::uint32_t kCandidatesPerWorkItem = 32U;
constexpr std::uint32_t kWorkItemsPerRecord = 128U;
constexpr std::uint32_t kSurvivorVerifyWorkGroupSize = 64U;
/* At 4.19M candidates/batch, a uniform target produces ~16,384 round-7
 * survivors. Launching 16,384 verifier items (256 WG64 groups) gives one item
 * per survivor in the typical case and strides cleanly for larger counts. */
constexpr std::size_t kSurvivorVerifyWorkItems = 16384U;

/* Device/host counter pair copied back in one 8-byte D2H transfer per batch.
 * Using 32-bit counters avoids requiring 64-bit device atomics on integrated
 * Intel GPUs and the CI CPU OpenCL runtime. */
struct LaunchCounters {
    std::uint32_t match_count;
    std::uint32_t survivor_count;
};

static_assert(sizeof(LaunchCounters) == 8U, "unexpected LaunchCounters layout");

/* Compile-time schedule accessors remove global USM reads for the fixed
 * 24-round CMD05 rotation and mode tables inside device kernels. */
struct ConstRoundRotations {
    inline __attribute__((always_inline)) std::uint8_t operator[](
        int round) const noexcept
    {
        return cmd05_round_key[round];
    }
};

struct ConstRoundModes {
    inline __attribute__((always_inline)) std::uint8_t operator[](
        int round) const noexcept
    {
        return cmd05_round_mode[round];
    }
};

struct TargetBytes {
    std::uint8_t bytes[8];

    inline __attribute__((always_inline)) std::uint8_t operator[](
        int index) const noexcept
    {
        return bytes[index];
    }
};

struct NativeDevice {
    sycl::device device;
    LocalDeviceIdentity identity;
    std::string stable_id;
    std::string display_name;
    std::string driver_version;
};

struct DiscoverySnapshot {
    std::vector<NativeDevice> devices;
    std::vector<std::string> warnings;
};

std::string level_zero_error(ze_result_t result)
{
    return "Level Zero error " + std::to_string(static_cast<unsigned>(result));
}

std::string sycl_error(const sycl::exception& error)
{
    return std::string(error.what()) + " (sycl_error=" +
           std::to_string(error.code().value()) + ", category=" +
           error.code().category().name() + ")";
}

std::string uuid_text(
    const std::array<std::uint8_t, kLocalDeviceUuidSize>& uuid)
{
    static constexpr char kHex[] = "0123456789abcdef";
    std::string result;
    result.reserve(kLocalDeviceUuidSize * 2U);
    for (const std::uint8_t byte : uuid) {
        result.push_back(kHex[byte >> 4U]);
        result.push_back(kHex[byte & 0x0FU]);
    }
    return result;
}

bool is_zero_byte(std::uint8_t byte)
{
    return byte == 0U;
}

LocalDeviceIdentity device_identity(const sycl::device& device)
{
    const ze_device_handle_t native =
        sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device);
    ze_device_properties_t properties{};
    properties.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    const ze_result_t status = zeDeviceGetProperties(native, &properties);
    if (status != ZE_RESULT_SUCCESS) {
        throw std::runtime_error(
            "query Level Zero device properties: " + level_zero_error(status));
    }
    LocalDeviceIdentity identity{};
    std::copy_n(properties.uuid.id, identity.uuid.size(), identity.uuid.begin());
    if (std::all_of(identity.uuid.begin(), identity.uuid.end(), is_zero_byte)) {
        throw std::runtime_error("Level Zero returned an all-zero device UUID");
    }
    identity.vendor_id = properties.vendorId;
    identity.device_id = properties.deviceId;
    return identity;
}

DiscoverySnapshot build_discovery_snapshot()
{
    DiscoverySnapshot snapshot;
    std::vector<sycl::platform> platforms;
    try {
        platforms = sycl::platform::get_platforms();
    } catch (const sycl::exception& error) {
        /* A host without any installed SYCL backend is normal for an optional
         * provider. Retain the error for opt-in field diagnostics while still
         * enumerating zero devices and leaving other executors available. */
        snapshot.warnings.push_back(
            "enumerate SYCL platforms: " + sycl_error(error));
        return snapshot;
    }

    for (const sycl::platform& platform : platforms) {
        if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero) {
            continue;
        }
        try {
            for (const sycl::device& device :
                 platform.get_devices(sycl::info::device_type::gpu)) {
                const LocalDeviceIdentity identity = device_identity(device);
                if (identity.vendor_id != kIntelVendorId) {
                    continue;
                }
                const std::string uuid_string = uuid_text(identity.uuid);
                snapshot.devices.push_back(NativeDevice{
                    device,
                    identity,
                    "sycl-" + uuid_string,
                    device.get_info<sycl::info::device::name>(),
                    device.get_info<sycl::info::device::driver_version>(),
                });
            }
        } catch (const sycl::exception& error) {
            snapshot.warnings.push_back(
                "Intel Level Zero discovery failed: " + sycl_error(error));
            snapshot.devices.clear();
            break;
        } catch (const std::exception& error) {
            snapshot.warnings.push_back(
                "Intel Level Zero discovery failed: " + std::string(error.what()));
            snapshot.devices.clear();
            break;
        }
    }
    return snapshot;
}

const DiscoverySnapshot& discovery_snapshot()
{
    static const DiscoverySnapshot snapshot = build_discovery_snapshot();
    return snapshot;
}

class AsyncErrors {
public:
    void record(const sycl::exception_list& exceptions)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const std::exception_ptr& exception : exceptions) {
            try {
                std::rethrow_exception(exception);
            } catch (const sycl::exception& error) {
                messages_.push_back(sycl_error(error));
            } catch (const std::exception& error) {
                messages_.push_back(error.what());
            } catch (...) {
                messages_.push_back("unknown asynchronous SYCL error");
            }
        }
    }

    std::string take()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string result;
        for (const std::string& message : messages_) {
            if (!result.empty()) {
                result += "; ";
            }
            result += message;
        }
        messages_.clear();
        return result;
    }

private:
    std::mutex mutex_;
    std::vector<std::string> messages_;
};

class AsyncHandler {
public:
    explicit AsyncHandler(std::shared_ptr<AsyncErrors> errors)
        : errors_(std::move(errors))
    {
    }

    void operator()(const sycl::exception_list& exceptions) const
    {
        errors_->record(exceptions);
    }

private:
    std::shared_ptr<AsyncErrors> errors_;
};

template <typename Value>
class DeviceMemory {
public:
    DeviceMemory(sycl::queue& queue, std::size_t count)
        : queue_(&queue), pointer_(sycl::malloc_device<Value>(count, queue))
    {
        if (pointer_ == nullptr) {
            throw std::runtime_error("SYCL device allocation returned null");
        }
    }

    ~DeviceMemory()
    {
        if (pointer_ == nullptr) {
            return;
        }
        try {
            /* A later queue submission can throw after an earlier command was
             * accepted. SYCL forbids freeing Unified Shared Memory while an
             * enqueued command may still use it, so establish completion here
             * even when the normal operation-level wait was never reached. */
            queue_->wait();
        } catch (...) {
            /* Retaining the allocation is safer than violating sycl::free's
             * lifetime precondition. Executor recovery destroys this backend,
             * and repeated failures escalate to process teardown, without
             * hiding the original exception. */
            return;
        }
        try {
            sycl::free(pointer_, *queue_);
        } catch (...) {
            /* Destructors cannot report a secondary deallocation failure. */
        }
    }

    DeviceMemory(const DeviceMemory&) = delete;
    DeviceMemory& operator=(const DeviceMemory&) = delete;

    Value* get() const noexcept { return pointer_; }

private:
    sycl::queue* queue_;
    Value* pointer_;
};

/* Distinct kernel name tags so -fsycl-device-code-split=per_kernel compiles
 * each variant into its own device image and production startup JITs only the
 * selected production kernels. */
template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
class SlmNative59Round7Kernel;
template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
class PrivateNative59Round7Kernel;
template <std::uint32_t WorkGroupSize>
class SlmKeyDataNative59CompactRound7Kernel;
template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
class LegacySlmFullRoundKernel;
template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
class FallbackFullRoundKernel;
class Round7SurvivorVerifyKernel;

constexpr std::array<PerformanceVariant, 6> kPerformanceVariants{{
    {KernelVariant::production_slm_native59_round7_64_auto_grf,
     "slm-native59-round7-wg64-auto-grf",
     "Plane-major local key planes, 59-gate composite S-boxes, deferred round-7, WG64, auto GRF",
     64U, true},
    {KernelVariant::private_native59_round7_64_auto_grf,
     "private-native59-round7-wg64-auto-grf",
     "Private key/data planes, 59-gate S-boxes, deferred round-7, WG64, auto GRF",
     64U, false},
    {KernelVariant::slm_key_data_native59_compact_round7_64,
     "slm-key-data-native59-compact-round7-wg64",
     "Plane-major local key+data planes, compact state, 59-gate S-boxes, deferred round-7, WG64 (128 GRF)",
     64U, false},
    {KernelVariant::esimd_bfn59_slm_key_data_round7_256grf,
     "esimd-bfn59-slm-key-data-round7-256grf",
     "ESIMD SIMD16 native 1-inst bfn, 59-gate S-boxes, SLM key+data, deferred round-7, 256 GRF",
     64U, false},
    {KernelVariant::legacy_slm_plane_major_64_auto_grf,
     "slm-plane-major-wg64-auto-grf",
     "Legacy v0.8.4 baseline: local key planes, 80-gate S-boxes, inline rounds, WG64, auto GRF",
     64U, false},
    {KernelVariant::slm_native59_round7_64,
     "slm-native59-round7-wg64",
     "Plane-major local key planes, 59-gate composite S-boxes, deferred round-7, WG64 (default GRF)",
     64U, false},
}};

const PerformanceVariant& variant_configuration(KernelVariant variant)
{
    for (const PerformanceVariant& configuration : kPerformanceVariants) {
        if (configuration.kernel == variant) {
            return configuration;
        }
    }
    throw std::invalid_argument("unknown SYCL kernel variant");
}

std::size_t required_local_memory(const PerformanceVariant& variant)
{
    switch (variant.kernel) {
    case KernelVariant::private_native59_round7_64_auto_grf:
        return 0U;
    case KernelVariant::slm_key_data_native59_compact_round7_64:
        return (56U + 64U) * variant.work_group_size * sizeof(std::uint32_t);
    case KernelVariant::esimd_bfn59_slm_key_data_round7_256grf:
        return esimd_detail::kGroupSlmBytes;
    case KernelVariant::production_slm_native59_round7_64_auto_grf:
    case KernelVariant::legacy_slm_plane_major_64_auto_grf:
    case KernelVariant::slm_native59_round7_64:
        return 56U * variant.work_group_size * sizeof(std::uint32_t);
    }
    throw std::invalid_argument("unknown SYCL kernel variant");
}

bool uses_deferred_round7(KernelVariant variant) noexcept
{
    return variant != KernelVariant::legacy_slm_plane_major_64_auto_grf;
}

struct FibreKernelInputs {
    const gpu::FibreWork* work;
    const std::uint16_t* pair_choices;
    TargetBytes target;
    LaunchCounters* counters;
    gpu::Round7Survivor* survivors;
    gpu::FibreMatch* matches;
    std::size_t logical_work_items;
};

template <std::uint32_t WorkGroupSize>
class LocalKeyPlanes {
public:
    LocalKeyPlanes(
        sycl::local_accessor<std::uint32_t, 1> storage,
        std::size_t local_index)
        : storage_(storage), local_index_(local_index)
    {
    }

    std::uint32_t& operator[](std::size_t plane) const
    {
        /* Plane-major layout gives adjacent work-items adjacent 4-byte
         * addresses for every plane access. No work-group barrier is needed:
         * each work-item exclusively owns one column. */
        return storage_[plane * WorkGroupSize + local_index_];
    }

private:
    sycl::local_accessor<std::uint32_t, 1> storage_;
    std::size_t local_index_;
};

template <std::uint32_t WorkGroupSize>
class LocalDataPlanes {
public:
    class Row {
    public:
        Row(sycl::local_accessor<std::uint32_t, 1> storage,
            std::size_t base_offset)
            : storage_(storage), base_offset_(base_offset)
        {
        }

        std::uint32_t& operator[](std::size_t bit) const
        {
            return storage_[base_offset_ + bit * WorkGroupSize];
        }

    private:
        sycl::local_accessor<std::uint32_t, 1> storage_;
        std::size_t base_offset_;
    };

    LocalDataPlanes(
        sycl::local_accessor<std::uint32_t, 1> storage,
        std::size_t local_index)
        : storage_(storage), local_index_(local_index)
    {
    }

    Row operator[](std::size_t byte) const
    {
        return Row(storage_, (56U + byte * 8U) * WorkGroupSize + local_index_);
    }

private:
    sycl::local_accessor<std::uint32_t, 1> storage_;
    std::size_t local_index_;
};

inline __attribute__((always_inline)) void record_match(
    const gpu::FibreWork& record,
    std::uint32_t local_candidate,
    const std::uint8_t key[7],
    LaunchCounters* counters,
    gpu::FibreMatch* matches)
{
    sycl::atomic_ref<std::uint32_t,
                     sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
        counter(counters->match_count);
    const std::uint32_t slot = counter.fetch_add(1U);
    if (slot < static_cast<std::uint32_t>(gpu::kFibreMatchCapacity)) {
        matches[slot].group = record.group;
        matches[slot].candidate = record.first_candidate + local_candidate;
        for (unsigned byte = 0U; byte < 7U; ++byte) {
            matches[slot].key[byte] = key[byte];
        }
    }
}

/* Primary rounds 22..7 search segment shared across storage policies. Any lane
 * matching target[7] is packed into a 16-byte Round7Survivor entry for the
 * follow-up verifier kernel. */
template <typename Core, typename KeyPlanes, typename DataPlanes>
void search_fibre_segment_round7(const FibreKernelInputs& inputs,
                                 std::size_t global_index,
                                 KeyPlanes key_planes,
                                 DataPlanes data)
{
    if (global_index >= inputs.logical_work_items) {
        return;
    }
    const std::size_t record_index = global_index / kWorkItemsPerRecord;
    const std::uint32_t segment = static_cast<std::uint32_t>(
        global_index % kWorkItemsPerRecord);
    const gpu::FibreWork record = inputs.work[record_index];
    const std::uint32_t first_local = segment * kCandidatesPerWorkItem;
    if (first_local >= record.candidate_count) {
        return;
    }

    std::uint32_t active = Core::bitslice_load_fibre_group(
        record, inputs.pair_choices, first_local, key_planes, data);
    active = Core::bitslice_run_through_round7(
        key_planes, data, active, ConstRoundRotations{}, ConstRoundModes{},
        inputs.target[7]);
    while (active != 0U) {
        const std::uint32_t lane = static_cast<std::uint32_t>(sycl::ctz(active));
        sycl::atomic_ref<std::uint32_t,
                         sycl::memory_order::relaxed,
                         sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            counter(inputs.counters->survivor_count);
        const std::uint32_t slot = counter.fetch_add(1U);
        if (slot < static_cast<std::uint32_t>(gpu::kRound7SurvivorCapacity)) {
            gpu::Round7Survivor entry{};
            entry.work_index = static_cast<std::uint32_t>(record_index);
            entry.local_candidate = first_local + lane;
            for (unsigned byte = 0U; byte < 8U; ++byte) {
                std::uint8_t value = 0U;
                for (unsigned bit = 0U; bit < 8U; ++bit) {
                    value = static_cast<std::uint8_t>(
                        value | (((data[byte][bit] >> lane) & 1U) << bit));
                }
                entry.data[byte] = value;
            }
            inputs.survivors[slot] = entry;
        }
        active &= active - 1U;
    }
}

/* Inline full-round search segment used by the legacy v0.8.4 comparator and as
 * the exact overflow fallback if an adversarial target exceeds
 * kRound7SurvivorCapacity. */
template <typename Core, typename KeyPlanes>
void search_fibre_segment_full(const FibreKernelInputs& inputs,
                               std::size_t global_index,
                               KeyPlanes key_planes)
{
    if (global_index >= inputs.logical_work_items) {
        return;
    }
    const std::size_t record_index = global_index / kWorkItemsPerRecord;
    const std::uint32_t segment = static_cast<std::uint32_t>(
        global_index % kWorkItemsPerRecord);
    const gpu::FibreWork record = inputs.work[record_index];
    const std::uint32_t first_local = segment * kCandidatesPerWorkItem;
    if (first_local >= record.candidate_count) {
        return;
    }

    std::uint32_t data[8][8];
    std::uint32_t active = Core::bitslice_load_fibre_group(
        record, inputs.pair_choices, first_local, key_planes, data);
    active = Core::bitslice_finish_after_first_round(
        key_planes, data, active, true, ConstRoundRotations{},
        ConstRoundModes{}, inputs.target);
    while (active != 0U) {
        const std::uint32_t lane = static_cast<std::uint32_t>(sycl::ctz(active));
        std::uint8_t key[7];
        Core::bitslice_unpack_fibre_key(
            record, inputs.pair_choices, first_local + lane, key);
        record_match(record, first_local + lane, key, inputs.counters,
                     inputs.matches);
        active &= active - 1U;
    }
}

/* Automatic GRF selection is a per-kernel Intel extension. Keeping it on the
 * operation object avoids a process-wide compiler setting and lets the
 * performance sidecar compare otherwise identical default- and automatic-GRF
 * kernels in one binary. */
template <bool AutomaticGrf>
auto register_properties()
{
    if constexpr (AutomaticGrf) {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size_automatic};
    } else {
        return sycl::ext::oneapi::experimental::properties{};
    }
}

template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
struct SlmNative59Round7Operation {
    FibreKernelInputs inputs;
    sycl::local_accessor<std::uint32_t, 1> key_plane_storage;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const
    {
        return register_properties<AutomaticGrf>();
    }

    void operator()(sycl::nd_item<1> item) const
    {
        LocalKeyPlanes<WorkGroupSize> key_planes(
            key_plane_storage, item.get_local_linear_id());
        std::uint32_t data[8][8];
        search_fibre_segment_round7<SyclNative59Core>(
            inputs, item.get_global_linear_id(), key_planes, data);
    }
};

template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
struct PrivateNative59Round7Operation {
    FibreKernelInputs inputs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const
    {
        return register_properties<AutomaticGrf>();
    }

    void operator()(sycl::nd_item<1> item) const
    {
        std::uint32_t key_planes[56];
        std::uint32_t data[8][8];
        search_fibre_segment_round7<SyclNative59Core>(
            inputs, item.get_global_linear_id(), key_planes, data);
    }
};

template <std::uint32_t WorkGroupSize>
struct SlmKeyDataNative59CompactRound7Operation {
    FibreKernelInputs inputs;
    sycl::local_accessor<std::uint32_t, 1> plane_storage;

    void operator()(sycl::nd_item<1> item) const
    {
        const std::size_t lid = item.get_local_linear_id();
        LocalKeyPlanes<WorkGroupSize> key_planes(plane_storage, lid);
        LocalDataPlanes<WorkGroupSize> data_planes(plane_storage, lid);
        search_fibre_segment_round7<SyclNative59CompactCore>(
            inputs, item.get_global_linear_id(), key_planes, data_planes);
    }
};

template <typename Core, std::uint32_t WorkGroupSize, bool AutomaticGrf>
struct SlmFullRoundOperation {
    FibreKernelInputs inputs;
    sycl::local_accessor<std::uint32_t, 1> key_plane_storage;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const
    {
        return register_properties<AutomaticGrf>();
    }

    void operator()(sycl::nd_item<1> item) const
    {
        LocalKeyPlanes<WorkGroupSize> key_planes(
            key_plane_storage, item.get_local_linear_id());
        search_fibre_segment_full<Core>(
            inputs, item.get_global_linear_id(), key_planes);
    }
};

struct Round7SurvivorVerifyOperation {
    FibreKernelInputs inputs;

    void operator()(sycl::nd_item<1> item) const
    {
        /* Uniform early exit when no candidates survived round 7 or when
         * overflow will trigger the host's inline full-round fallback. */
        const std::uint32_t total = inputs.counters->survivor_count;
        if (total == 0U ||
            total > static_cast<std::uint32_t>(gpu::kRound7SurvivorCapacity)) {
            return;
        }
        const std::size_t stride = item.get_global_range(0);
        for (std::size_t index = item.get_global_linear_id(); index < total;
             index += stride) {
            const gpu::Round7Survivor entry = inputs.survivors[index];
            const gpu::FibreWork record = inputs.work[entry.work_index];
            std::uint8_t key[7];
            SyclNative59Core::bitslice_unpack_fibre_key(
                record, inputs.pair_choices, entry.local_candidate, key);
            std::uint8_t state[8];
            for (unsigned byte = 0U; byte < 8U; ++byte) {
                state[byte] = entry.data[byte];
            }
            if (gpu::scalar_verify_rounds6_to_0(
                    key, state, ConstRoundRotations{}, ConstRoundModes{},
                    inputs.target)) {
                record_match(record, entry.local_candidate, key,
                             inputs.counters, inputs.matches);
            }
        }
    }
};

std::size_t round_up(std::size_t value, std::size_t alignment)
{
    return ((value + alignment - 1U) / alignment) * alignment;
}

}  // namespace

const std::array<PerformanceVariant, 6>& performance_variants() noexcept
{
    return kPerformanceVariants;
}

const PerformanceVariant* find_performance_variant(
    std::string_view id) noexcept
{
    for (const PerformanceVariant& variant : kPerformanceVariants) {
        if (variant.id == id) {
            return &variant;
        }
    }
    return nullptr;
}

DiscoveryResult discover_devices()
{
    const DiscoverySnapshot& snapshot = discovery_snapshot();
    DiscoveryResult result;
    result.warnings = snapshot.warnings;
    result.devices.reserve(snapshot.devices.size());
    for (std::size_t index = 0U; index < snapshot.devices.size(); ++index) {
        const NativeDevice& device = snapshot.devices[index];
        result.devices.push_back(DeviceInfo{
            static_cast<std::uint32_t>(index),
            device.stable_id,
            device.display_name,
        });
    }
    return result;
}

class SyclBackend::Implementation {
public:
    Implementation(std::uint32_t provider_index, KernelVariant variant)
        : Implementation(select_device(provider_index), variant)
    {
    }

    explicit Implementation(KernelVariant variant)
        : Implementation(select_kernel_test_device(), variant)
    {
    }

    Implementation(NativeDevice device, KernelVariant variant)
        : device_(std::move(device)),
          variant_(variant_configuration(variant)),
          asynchronous_errors_(std::make_shared<AsyncErrors>()),
          queue_(device_.device, AsyncHandler(asynchronous_errors_),
                 sycl::property_list{sycl::property::queue::in_order{}}),
          domain_(gpu::build_fibre_domain(gpu::full_byte_positions())),
          pair_choices_(queue_, domain_.pair_choices.size()),
          device_work_(
              queue_, static_cast<std::size_t>(
                          gpu::kSyclExecutionProfile.maximum_work_records)),
          device_counters_(queue_, 1U),
          device_survivors_(
              queue_,
              uses_deferred_round7(variant_.kernel)
                  ? static_cast<std::size_t>(gpu::kRound7SurvivorCapacity)
                  : 1U),
          device_matches_(
              queue_, static_cast<std::size_t>(gpu::kFibreMatchCapacity)),
          fingerprint_(sycl_provider::configuration_fingerprint(
              device_.driver_version,
              non_unique_device_class(device_.identity),
              variant_.work_group_size,
              variant_.id))
    {
        const std::size_t maximum_work_group =
            device_.device.get_info<sycl::info::device::max_work_group_size>();
        if (maximum_work_group < variant_.work_group_size) {
            throw std::runtime_error(
                "Intel GPU maximum work-group size is below the selected "
                "variant's requirement of " +
                std::to_string(variant_.work_group_size));
        }
        const std::size_t available_local_memory =
            device_.device.get_info<sycl::info::device::local_mem_size>();
        const std::size_t variant_local_memory = required_local_memory(variant_);
        if (available_local_memory < variant_local_memory) {
            throw std::runtime_error(
                "Intel GPU local memory is below the selected variant's "
                "requirement of " + std::to_string(variant_local_memory) +
                " bytes");
        }
        queue_.memcpy(pair_choices_.get(), domain_.pair_choices.data(),
                      domain_.pair_choices.size() * sizeof(std::uint16_t));
        wait("initialize SYCL device constants");
    }

    std::string_view fingerprint() const noexcept { return fingerprint_; }

    std::uint64_t benchmark()
    {
        constexpr std::uint16_t kBenchmarkSum = 100U;
        const std::uint64_t first_group = gpu::canonical_group_number(
            kBenchmarkSum, kBenchmarkSum, kBenchmarkSum, 0U);
        cmd05::Output target{};
        target.fill(0xFFU);
        const auto started = std::chrono::steady_clock::now();
        const SearchResult result = search(first_group, first_group + 1U,
                                           target, {}, {}, {});
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count();
        if (elapsed <= 0) {
            throw std::runtime_error("SYCL benchmark clock did not advance");
        }
        const std::uint64_t nanoseconds = static_cast<std::uint64_t>(elapsed);
        const std::uint64_t rate = result.candidates_tested *
                                   UINT64_C(1000000000) / nanoseconds;
        return rate == 0U ? 1U : rate;
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback& batch_callback)
    {
        if (end_group < first_group ||
            end_group > cmd05::kCanonicalGroupCount) {
            throw std::out_of_range("SYCL search fibre interval is invalid");
        }
        if (first_group == end_group) {
            return SearchResult{0U, 0U};
        }
        try {
            return search_valid_interval(first_group, end_group, target,
                                         candidate_callback, progress_callback,
                                         batch_callback);
        } catch (const CallbackFailure&) {
            throw;
        } catch (const sycl::exception& error) {
            throw std::runtime_error("SYCL search failed: " +
                                     sycl_error(error));
        } catch (const std::exception& error) {
            throw std::runtime_error("SYCL search failed: " +
                                     std::string(error.what()));
        }
    }

private:
    static NativeDevice select_kernel_test_device()
    {
        const sycl::device device{sycl::default_selector_v};
        LocalDeviceIdentity identity{};
        identity.vendor_id =
            device.get_info<sycl::info::device::vendor_id>();
        return NativeDevice{
            device,
            identity,
            "sycl-kernel-test-device",
            device.get_info<sycl::info::device::name>(),
            device.get_info<sycl::info::device::driver_version>(),
        };
    }

    static NativeDevice select_device(std::uint32_t provider_index)
    {
        const DiscoverySnapshot& snapshot = discovery_snapshot();
        if (provider_index >= snapshot.devices.size()) {
            throw std::out_of_range("SYCL provider device index is invalid");
        }
        const NativeDevice selected = snapshot.devices[provider_index];
        if (device_identity(selected.device).uuid != selected.identity.uuid) {
            throw std::runtime_error(
                "Intel GPU UUID changed after provider discovery");
        }
        return selected;
    }

    void wait(std::string_view operation)
    {
        try {
            queue_.wait_and_throw();
        } catch (const sycl::exception& error) {
            const std::string asynchronous = asynchronous_errors_->take();
            std::string detail = sycl_error(error);
            if (!asynchronous.empty()) {
                detail += "; " + asynchronous;
            }
            throw std::runtime_error(std::string(operation) + ": " + detail);
        }
        const std::string asynchronous = asynchronous_errors_->take();
        if (!asynchronous.empty()) {
            throw std::runtime_error(std::string(operation) + ": " +
                                     asynchronous);
        }
    }

    SearchResult search_valid_interval(
        std::uint64_t first_group, std::uint64_t end_group,
        const cmd05::Output& target,
        const CandidateCallback& candidate_callback,
        const ProgressCallback& progress_callback,
        const BatchCallback& batch_callback)
    {
        TargetBytes kernel_target{};
        std::copy_n(target.data(), target.size(), kernel_target.bytes);

        gpu::FibreWorkSource source(domain_, first_group,
                                    end_group - first_group);
        gpu::FibreBatchPreparer preparer(domain_);
        std::vector<gpu::FibreWork> work;
        work.reserve(static_cast<std::size_t>(
            gpu::kSyclExecutionProfile.maximum_work_records));
        std::uint64_t candidates_tested = 0U;
        std::uint64_t candidates_found = 0U;
        std::uint64_t reported_groups = 0U;

        while (true) {
            const gpu::PreparedBatchSummary batch = preparer.fill_host_cached(
                source, work,
                static_cast<std::size_t>(
                    gpu::kSyclExecutionProfile.maximum_work_records));
            if (batch.record_count == 0U) {
                break;
            }

            const LaunchCounters zero_counters{0U, 0U};
            LaunchCounters host_counters{0U, 0U};
            queue_.memcpy(device_work_.get(), work.data(),
                          work.size() * sizeof(gpu::FibreWork));
            queue_.memcpy(device_counters_.get(), &zero_counters,
                          sizeof(zero_counters));

            const std::size_t logical_work_items =
                work.size() * kWorkItemsPerRecord;
            const FibreKernelInputs inputs{
                device_work_.get(), pair_choices_.get(), kernel_target,
                device_counters_.get(), device_survivors_.get(),
                device_matches_.get(), logical_work_items,
            };
            submit_fibre_kernel(inputs);
            if (uses_deferred_round7(variant_.kernel)) {
                submit_survivor_verify_kernel(inputs);
            }
            /* Fuse counter readback into the same in-order submission so the
             * common zero-match batch pays only one host synchronization. */
            queue_.memcpy(&host_counters, device_counters_.get(),
                          sizeof(host_counters));
            wait("execute SYCL fibre batch");

            if (uses_deferred_round7(variant_.kernel) &&
                host_counters.survivor_count >
                    static_cast<std::uint32_t>(gpu::kRound7SurvivorCapacity)) {
                /* Adversarial-target survivor overflow: rerun this batch with
                 * the inline full-round kernel so zero candidates are lost. */
                queue_.memcpy(device_counters_.get(), &zero_counters,
                              sizeof(zero_counters));
                submit_fallback_full_round_kernel(inputs);
                queue_.memcpy(&host_counters, device_counters_.get(),
                              sizeof(host_counters));
                wait("execute SYCL overflow fallback batch");
            }

            if (host_counters.match_count > gpu::kFibreMatchCapacity) {
                throw std::runtime_error(
                    "SYCL match buffer exhausted; batch result is incomplete");
            }

            std::vector<gpu::FibreMatch> raw_matches(host_counters.match_count);
            if (host_counters.match_count != 0U) {
                queue_.memcpy(raw_matches.data(), device_matches_.get(),
                              raw_matches.size() * sizeof(gpu::FibreMatch));
                wait("copy SYCL match records");
            }
            const std::vector<cmd05::Key> validated = validate_matches(
                std::move(raw_matches), first_group, end_group, target);
            for (const cmd05::Key& key : validated) {
                if (candidate_callback && !candidate_callback(key)) {
                    throw CallbackFailure("candidate");
                }
            }
            candidates_found += validated.size();
            candidates_tested += batch.candidate_count;

            const std::uint64_t completed_groups = source.completed_groups();
            if (completed_groups != reported_groups) {
                if (progress_callback) {
                    if (!progress_callback(completed_groups)) {
                        throw CallbackFailure("progress");
                    }
                }
                reported_groups = completed_groups;
            }
            if (batch_callback && !batch_callback()) {
                throw CallbackFailure("batch completion");
            }
        }

        const std::uint64_t expected_candidates =
            cmd05::candidate_count(first_group, end_group);
        if (candidates_tested != expected_candidates) {
            throw std::runtime_error(
                "SYCL candidate count disagrees with canonical arithmetic");
        }
        return SearchResult{candidates_tested, candidates_found};
    }

    void submit_fibre_kernel(const FibreKernelInputs& inputs)
    {
        const std::size_t global_size = round_up(
            inputs.logical_work_items, variant_.work_group_size);
        switch (variant_.kernel) {
        case KernelVariant::production_slm_native59_round7_64_auto_grf:
            queue_.submit([&](sycl::handler& handler) {
                sycl::local_accessor<std::uint32_t, 1> storage(
                    sycl::range<1>(56U * 64U), handler);
                handler.parallel_for<SlmNative59Round7Kernel<64U, true>>(
                    sycl::nd_range<1>(global_size, 64U),
                    SlmNative59Round7Operation<64U, true>{inputs, storage});
            });
            break;
        case KernelVariant::private_native59_round7_64_auto_grf:
            queue_.submit([&](sycl::handler& handler) {
                handler.parallel_for<PrivateNative59Round7Kernel<64U, true>>(
                    sycl::nd_range<1>(global_size, 64U),
                    PrivateNative59Round7Operation<64U, true>{inputs});
            });
            break;
        case KernelVariant::slm_key_data_native59_compact_round7_64:
            queue_.submit([&](sycl::handler& handler) {
                sycl::local_accessor<std::uint32_t, 1> storage(
                    sycl::range<1>((56U + 64U) * 64U), handler);
                handler.parallel_for<SlmKeyDataNative59CompactRound7Kernel<64U>>(
                    sycl::nd_range<1>(global_size, 64U),
                    SlmKeyDataNative59CompactRound7Operation<64U>{
                        inputs, storage});
            });
            break;
        case KernelVariant::esimd_bfn59_slm_key_data_round7_256grf: {
            const std::size_t esimd_threads =
                inputs.logical_work_items / esimd_detail::kEsimdLanes;
            const std::size_t esimd_global = round_up(
                esimd_threads, esimd_detail::kEsimdThreadsPerGroup);
            const esimd_detail::EsimdRound7Inputs esimd_inputs{
                inputs.work, inputs.pair_choices, inputs.target[7],
                &inputs.counters->survivor_count, inputs.survivors,
                esimd_threads,
            };
            queue_.submit([&](sycl::handler& handler) {
                handler.parallel_for<
                    esimd_detail::EsimdBfn59SlmKeyDataRound7Kernel>(
                    sycl::nd_range<1>(esimd_global,
                                      esimd_detail::kEsimdThreadsPerGroup),
                    esimd_detail::EsimdBfn59SlmKeyDataRound7Operation{
                        esimd_inputs});
            });
            break;
        }
        case KernelVariant::legacy_slm_plane_major_64_auto_grf:
            queue_.submit([&](sycl::handler& handler) {
                sycl::local_accessor<std::uint32_t, 1> storage(
                    sycl::range<1>(56U * 64U), handler);
                handler.parallel_for<LegacySlmFullRoundKernel<64U, true>>(
                    sycl::nd_range<1>(global_size, 64U),
                    SlmFullRoundOperation<SyclLegacyBitsliceCore, 64U, true>{
                        inputs, storage});
            });
            break;
        case KernelVariant::slm_native59_round7_64:
            queue_.submit([&](sycl::handler& handler) {
                sycl::local_accessor<std::uint32_t, 1> storage(
                    sycl::range<1>(56U * 64U), handler);
                handler.parallel_for<SlmNative59Round7Kernel<64U, false>>(
                    sycl::nd_range<1>(global_size, 64U),
                    SlmNative59Round7Operation<64U, false>{inputs, storage});
            });
            break;
        }
    }

    void submit_survivor_verify_kernel(const FibreKernelInputs& inputs)
    {
        queue_.submit([&](sycl::handler& handler) {
            handler.parallel_for<Round7SurvivorVerifyKernel>(
                sycl::nd_range<1>(kSurvivorVerifyWorkItems,
                                  kSurvivorVerifyWorkGroupSize),
                Round7SurvivorVerifyOperation{inputs});
        });
    }

    void submit_fallback_full_round_kernel(const FibreKernelInputs& inputs)
    {
        const std::size_t global_size = round_up(inputs.logical_work_items, 64U);
        const bool auto_grf =
            variant_.kernel ==
                KernelVariant::production_slm_native59_round7_64_auto_grf ||
            variant_.kernel ==
                KernelVariant::private_native59_round7_64_auto_grf ||
            variant_.kernel ==
                KernelVariant::esimd_bfn59_slm_key_data_round7_256grf;
        if (auto_grf) {
            queue_.submit([&](sycl::handler& handler) {
                sycl::local_accessor<std::uint32_t, 1> storage(
                    sycl::range<1>(56U * 64U), handler);
                handler.parallel_for<FallbackFullRoundKernel<64U, true>>(
                    sycl::nd_range<1>(global_size, 64U),
                    SlmFullRoundOperation<SyclNative59Core, 64U, true>{
                        inputs, storage});
            });
        } else {
            queue_.submit([&](sycl::handler& handler) {
                sycl::local_accessor<std::uint32_t, 1> storage(
                    sycl::range<1>(56U * 64U), handler);
                handler.parallel_for<FallbackFullRoundKernel<64U, false>>(
                    sycl::nd_range<1>(global_size, 64U),
                    SlmFullRoundOperation<SyclNative59Core, 64U, false>{
                        inputs, storage});
            });
        }
    }

    NativeDevice device_;
    PerformanceVariant variant_;
    std::shared_ptr<AsyncErrors> asynchronous_errors_;
    sycl::queue queue_;
    gpu::FibreDomain domain_;
    DeviceMemory<std::uint16_t> pair_choices_;
    DeviceMemory<gpu::FibreWork> device_work_;
    DeviceMemory<LaunchCounters> device_counters_;
    DeviceMemory<gpu::Round7Survivor> device_survivors_;
    DeviceMemory<gpu::FibreMatch> device_matches_;
    std::string fingerprint_;
};

SyclBackend::SyclBackend(std::uint32_t provider_index,
                         KernelVariant variant) try
    : implementation_(std::make_unique<Implementation>(provider_index, variant))
{
} catch (const sycl::exception& error) {
    throw std::runtime_error("create SYCL backend: " + sycl_error(error));
}

SyclBackend::SyclBackend(KernelTestDevice, KernelVariant variant) try
    : implementation_(std::make_unique<Implementation>(variant))
{
} catch (const sycl::exception& error) {
    throw std::runtime_error("create SYCL kernel-test backend: " +
                             sycl_error(error));
}

SyclBackend::~SyclBackend() = default;

std::unique_ptr<SyclBackend> SyclBackend::create_for_kernel_test(
    KernelVariant variant)
{
    return std::unique_ptr<SyclBackend>(
        new SyclBackend(KernelTestDevice{}, variant));
}

std::string_view SyclBackend::configuration_fingerprint() const noexcept
{
    return implementation_->fingerprint();
}

std::uint64_t SyclBackend::benchmark()
{
    return implementation_->benchmark();
}

SearchResult SyclBackend::search(
    std::uint64_t first_group, std::uint64_t end_group,
    const cmd05::Output& target,
    const CandidateCallback& candidate_callback,
    const ProgressCallback& progress_callback,
    const BatchCallback& batch_callback)
{
    return implementation_->search(first_group, end_group, target,
                                   candidate_callback, progress_callback,
                                   batch_callback);
}

}  // namespace keysearcher::sycl_provider
