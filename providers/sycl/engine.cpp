/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Intel Level Zero discovery and SYCL search engine. The host constructs
 * bounded canonical fibre records, the kernel evaluates 32 candidates per
 * work-item with the shared bitsliced core, and the host independently checks
 * every match before publishing it. Queue, allocation and asynchronous errors
 * remain owned by this translation unit.
 */
#include "engine.hpp"

#include "bitslice_device.hpp"
#include "fingerprint.hpp"
#include "result_validation.hpp"
#include "../../src/cpu_cmd05_constants.h"
#include "../../src/gpu/fibre_schedule.hpp"
#include "../../src/gpu/execution_profiles.hpp"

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
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace keysearcher::sycl_provider {
namespace {

constexpr std::uint32_t kIntelVendorId = 0x8086U;
constexpr std::uint32_t kCandidatesPerWorkItem = 32U;
constexpr std::uint32_t kWorkItemsPerRecord = 128U;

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

template <bool AutomaticGrf>
class PrivateFibreSearchKernel;
template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
class LocalFibreSearchKernel;

constexpr std::array<PerformanceVariant, 6> kPerformanceVariants{{
    {KernelVariant::production_slm_plane_major_64_auto_grf,
     "slm-plane-major-wg64-auto-grf",
     "Plane-major local key planes, work-group 64, automatic GRF",
     64U, true},
    {KernelVariant::private_128,
     "private-wg128", "Private key planes, work-group 128",
     128U, false},
    {KernelVariant::private_128_auto_grf,
     "private-wg128-auto-grf",
     "Private key planes, work-group 128, automatic GRF",
     128U, false},
    {KernelVariant::slm_plane_major_64,
     "slm-plane-major-wg64", "Plane-major local key planes, work-group 64",
     64U, false},
    {KernelVariant::slm_plane_major_128,
     "slm-plane-major-wg128", "Plane-major local key planes, work-group 128",
     128U, false},
    {KernelVariant::slm_plane_major_256,
     "slm-plane-major-wg256", "Plane-major local key planes, work-group 256",
     256U, false},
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
    if (variant.kernel == KernelVariant::private_128 ||
        variant.kernel == KernelVariant::private_128_auto_grf) {
        return 0U;
    }
    return 56U * variant.work_group_size * sizeof(std::uint32_t);
}

/* Return the index of the least-significant set bit. The search kernel calls
 * this helper only while its active-lane mask is non-zero. The host half of
 * IntelLLVM's split Release compilation does not retain the device-only call
 * sites. */
[[maybe_unused]] std::uint32_t first_set_bit(std::uint32_t value)
{
    std::uint32_t bit = 0U;
    while (((value >> bit) & 1U) == 0U) {
        ++bit;
    }
    return bit;
}

struct FibreKernelInputs {
    const gpu::FibreWork* work;
    const std::uint16_t* pair_choices;
    const std::uint8_t* round_rotations;
    const std::uint8_t* round_modes;
    const std::uint8_t* target;
    std::uint32_t* match_count;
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
        /* Plane-major layout gives adjacent work-items adjacent addresses for
         * every key-plane access. No barrier is needed: a work-item owns one
         * column for the complete kernel invocation. */
        return storage_[plane * WorkGroupSize + local_index_];
    }

private:
    sycl::local_accessor<std::uint32_t, 1> storage_;
    std::size_t local_index_;
};

template <typename KeyPlanes>
void search_fibre_segment(const FibreKernelInputs& inputs,
                          std::size_t global_index,
                          KeyPlanes key_planes)
{
    /* The complete search is shared by private and local-memory ownership
     * policies. KeyPlanes deliberately requires only indexed read/write
     * access, keeping storage policy out of the cryptographic implementation. */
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
    std::uint32_t active = SyclBitsliceCore::bitslice_load_fibre_group(
        record, inputs.pair_choices, first_local, key_planes, data);
    active = SyclBitsliceCore::bitslice_finish_after_first_round(
        key_planes, data, active, true, inputs.round_rotations,
        inputs.round_modes, inputs.target);
    while (active != 0U) {
        const std::uint32_t lane = first_set_bit(active);
        std::uint8_t key[7];
        SyclBitsliceCore::bitslice_unpack_fibre_key(
            record, inputs.pair_choices, first_local + lane, key);

        sycl::atomic_ref<std::uint32_t,
                         sycl::memory_order::relaxed,
                         sycl::memory_scope::device,
                         sycl::access::address_space::global_space>
            counter(*inputs.match_count);
        const std::uint32_t slot = counter.fetch_add(1U);
        if (slot < static_cast<std::uint32_t>(gpu::kFibreMatchCapacity)) {
            inputs.matches[slot].group = record.group;
            inputs.matches[slot].candidate = record.first_candidate +
                                             first_local + lane;
            for (unsigned byte = 0U; byte < 7U; ++byte) {
                inputs.matches[slot].key[byte] = key[byte];
            }
        }
        active &= active - 1U;
    }
}

/* Automatic GRF selection is a per-kernel Intel extension. Keeping it on the
 * operation object avoids a process-wide compiler setting and lets the
 * performance sidecar compare otherwise identical default- and automatic-GRF
 * kernels in one binary. On current Battlemage compilers, automatic selection
 * can trade some hardware threads for enough registers to avoid costly spills. */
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

template <bool AutomaticGrf>
struct PrivateFibreSearchOperation {
    FibreKernelInputs inputs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const
    {
        return register_properties<AutomaticGrf>();
    }

    /* One work-item owns one 32-candidate segment. A fixed group of 128
     * work-items therefore covers the scheduler's largest 4096-candidate
     * record without device-side variable launch geometry. */
    void operator()(sycl::nd_item<1> item) const
    {
        const std::size_t global_index = item.get_global_linear_id();
        std::uint32_t key_planes[56];
        search_fibre_segment(inputs, global_index, key_planes);
    }
};

template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
struct LocalFibreSearchOperation {
    FibreKernelInputs inputs;
    sycl::local_accessor<std::uint32_t, 1> key_plane_storage;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const
    {
        return register_properties<AutomaticGrf>();
    }

    void operator()(sycl::nd_item<1> item) const
    {
        const std::size_t global_index = item.get_global_linear_id();
        LocalKeyPlanes<WorkGroupSize> key_planes(
            key_plane_storage, item.get_local_linear_id());
        search_fibre_segment(inputs, global_index, key_planes);
    }
};

template <bool AutomaticGrf>
class PrivateFibreCommandGroup {
public:
    PrivateFibreCommandGroup(FibreKernelInputs inputs, std::size_t global_size)
        : inputs_(inputs), global_size_(global_size)
    {
    }

    void operator()(sycl::handler& handler) const
    {
        handler.parallel_for<PrivateFibreSearchKernel<AutomaticGrf>>(
            sycl::nd_range<1>(global_size_, 128U),
            PrivateFibreSearchOperation<AutomaticGrf>{inputs_});
    }

private:
    FibreKernelInputs inputs_;
    std::size_t global_size_;
};

template <std::uint32_t WorkGroupSize, bool AutomaticGrf>
class LocalFibreCommandGroup {
public:
    LocalFibreCommandGroup(FibreKernelInputs inputs, std::size_t global_size)
        : inputs_(inputs), global_size_(global_size)
    {
    }

    void operator()(sycl::handler& handler) const
    {
        sycl::local_accessor<std::uint32_t, 1> key_plane_storage(
            sycl::range<1>(56U * WorkGroupSize), handler);
        handler.parallel_for<
            LocalFibreSearchKernel<WorkGroupSize, AutomaticGrf>>(
            sycl::nd_range<1>(global_size_, WorkGroupSize),
            LocalFibreSearchOperation<WorkGroupSize, AutomaticGrf>{
                inputs_, key_plane_storage});
    }

private:
    FibreKernelInputs inputs_;
    std::size_t global_size_;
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
          round_rotations_(queue_, CMD05_ROUND_COUNT),
          round_modes_(queue_, CMD05_ROUND_COUNT),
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
        queue_.memcpy(round_rotations_.get(), cmd05_round_key,
                      CMD05_ROUND_COUNT * sizeof(std::uint8_t));
        queue_.memcpy(round_modes_.get(), cmd05_round_mode,
                      CMD05_ROUND_COUNT * sizeof(std::uint8_t));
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
        DeviceMemory<gpu::FibreWork> device_work(
            queue_, static_cast<std::size_t>(
                        gpu::kSyclExecutionProfile.maximum_work_records));
        DeviceMemory<std::uint8_t> device_target(queue_, target.size());
        DeviceMemory<std::uint32_t> device_match_count(queue_, 1U);
        DeviceMemory<gpu::FibreMatch> device_matches(
            queue_, static_cast<std::size_t>(gpu::kFibreMatchCapacity));
        queue_.memcpy(device_target.get(), target.data(), target.size());
        wait("copy SYCL search target");

        gpu::FibreWorkSource source(domain_, first_group,
                                    end_group - first_group);
        std::vector<gpu::FibreWork> work;
        work.reserve(static_cast<std::size_t>(
            gpu::kSyclExecutionProfile.maximum_work_records));
        std::uint64_t candidates_tested = 0U;
        std::uint64_t candidates_found = 0U;
        std::uint64_t reported_groups = 0U;
        std::optional<std::uint64_t> prepared_group;
        std::uint8_t prepared_first_round = 0U;

        while (true) {
            work.clear();
            std::uint64_t batch_candidates = 0U;
            while (work.size() <
                   gpu::kSyclExecutionProfile.maximum_work_records) {
                gpu::FibreWork record{};
                if (!source.next(&record,
                                 std::numeric_limits<std::uint32_t>::max())) {
                    break;
                }
                /* Every record belonging to the same canonical fibre shares
                 * the same mirrored pair sums and centre byte, so round 23
                 * needs to be evaluated only when the group changes. */
                if (!prepared_group || *prepared_group != record.group) {
                    const cmd05::Key representative =
                        gpu::key_for_work_candidate(domain_, record, 0U);
                    prepared_first_round =
                        cmd05::first_round_output(representative);
                    prepared_group = record.group;
                }
                record.first_round_output = prepared_first_round;
                batch_candidates += record.candidate_count;
                work.push_back(record);
            }
            if (work.empty()) {
                break;
            }

            const std::uint32_t zero = 0U;
            queue_.memcpy(device_work.get(), work.data(),
                          work.size() * sizeof(gpu::FibreWork));
            queue_.memcpy(device_match_count.get(), &zero, sizeof(zero));
            const std::size_t logical_work_items =
                work.size() * kWorkItemsPerRecord;
            const FibreKernelInputs inputs{
                device_work.get(), pair_choices_.get(), round_rotations_.get(),
                round_modes_.get(), device_target.get(),
                device_match_count.get(), device_matches.get(),
                logical_work_items,
            };
            submit_fibre_kernel(inputs);
            wait("execute SYCL fibre kernel");

            std::uint32_t match_count = 0U;
            queue_.memcpy(&match_count, device_match_count.get(),
                          sizeof(match_count));
            wait("copy SYCL match count");
            if (match_count > gpu::kFibreMatchCapacity) {
                throw std::runtime_error(
                    "SYCL match buffer exhausted; batch result is incomplete");
            }

            std::vector<gpu::FibreMatch> raw_matches(match_count);
            if (match_count != 0U) {
                queue_.memcpy(raw_matches.data(), device_matches.get(),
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
            candidates_tested += batch_candidates;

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
        case KernelVariant::production_slm_plane_major_64_auto_grf:
            queue_.submit(
                LocalFibreCommandGroup<64U, true>(inputs, global_size));
            break;
        case KernelVariant::private_128:
            queue_.submit(
                PrivateFibreCommandGroup<false>(inputs, global_size));
            break;
        case KernelVariant::private_128_auto_grf:
            queue_.submit(
                PrivateFibreCommandGroup<true>(inputs, global_size));
            break;
        case KernelVariant::slm_plane_major_64:
            queue_.submit(
                LocalFibreCommandGroup<64U, false>(inputs, global_size));
            break;
        case KernelVariant::slm_plane_major_128:
            queue_.submit(
                LocalFibreCommandGroup<128U, false>(inputs, global_size));
            break;
        case KernelVariant::slm_plane_major_256:
            queue_.submit(
                LocalFibreCommandGroup<256U, false>(inputs, global_size));
            break;
        }
    }

    NativeDevice device_;
    PerformanceVariant variant_;
    std::shared_ptr<AsyncErrors> asynchronous_errors_;
    sycl::queue queue_;
    gpu::FibreDomain domain_;
    DeviceMemory<std::uint16_t> pair_choices_;
    DeviceMemory<std::uint8_t> round_rotations_;
    DeviceMemory<std::uint8_t> round_modes_;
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
