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

class FibreSearchKernel;

/* Return the index of the least-significant set bit. The search kernel calls
 * this helper only while its active-lane mask is non-zero. */
std::uint32_t first_set_bit(std::uint32_t value)
{
    std::uint32_t bit = 0U;
    while (((value >> bit) & 1U) == 0U) {
        ++bit;
    }
    return bit;
}

struct FibreSearchOperation {
    const gpu::FibreWork* work;
    const std::uint16_t* pair_choices;
    const std::uint8_t* round_rotations;
    const std::uint8_t* round_modes;
    const std::uint8_t* target;
    std::uint32_t* match_count;
    gpu::FibreMatch* matches;

    /* One work-item owns one 32-candidate segment. A fixed group of 128
     * work-items therefore covers the scheduler's largest 4096-candidate
     * record without device-side variable launch geometry. */
    void operator()(sycl::nd_item<1> item) const
    {
        const std::size_t global_index = item.get_global_linear_id();
        const std::size_t record_index = global_index / kWorkItemsPerRecord;
        const std::uint32_t segment = static_cast<std::uint32_t>(
            global_index % kWorkItemsPerRecord);
        const gpu::FibreWork record = work[record_index];
        const std::uint32_t first_local = segment * kCandidatesPerWorkItem;
        if (first_local >= record.candidate_count) {
            return;
        }

        std::uint32_t key_planes[56];
        std::uint32_t data[8][8];
        std::uint32_t active = SyclBitsliceCore::bitslice_load_fibre_group(
            record, pair_choices, first_local, key_planes, data);
        active = SyclBitsliceCore::bitslice_finish_after_first_round(
            key_planes, data, active, true, round_rotations, round_modes, target);
        while (active != 0U) {
            const std::uint32_t lane = first_set_bit(active);
            std::uint8_t key[7];
            SyclBitsliceCore::bitslice_unpack_fibre_key(
                record, pair_choices, first_local + lane, key);

            sycl::atomic_ref<std::uint32_t,
                             sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                counter(*match_count);
            const std::uint32_t slot = counter.fetch_add(1U);
            if (slot < static_cast<std::uint32_t>(gpu::kFibreMatchCapacity)) {
                matches[slot].group = record.group;
                matches[slot].candidate = record.first_candidate +
                                          first_local + lane;
                for (unsigned byte = 0U; byte < 7U; ++byte) {
                    matches[slot].key[byte] = key[byte];
                }
            }
            active &= active - 1U;
        }
    }
};

class FibreCommandGroup {
public:
    FibreCommandGroup(FibreSearchOperation operation, std::size_t global_size)
        : operation_(operation), global_size_(global_size)
    {
    }

    void operator()(sycl::handler& handler) const
    {
        handler.parallel_for<FibreSearchKernel>(
            sycl::nd_range<1>(global_size_,
                              gpu::kSyclExecutionProfile.work_group_size),
            operation_);
    }

private:
    FibreSearchOperation operation_;
    std::size_t global_size_;
};

}  // namespace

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
    explicit Implementation(std::uint32_t provider_index)
        : device_(select_device(provider_index)),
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
              gpu::kSyclExecutionProfile.work_group_size))
    {
        const std::size_t maximum_work_group =
            device_.device.get_info<sycl::info::device::max_work_group_size>();
        if (maximum_work_group <
            gpu::kSyclExecutionProfile.work_group_size) {
            throw std::runtime_error(
                "Intel GPU maximum work-group size is below 128");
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
                const cmd05::Key representative =
                    gpu::key_for_work_candidate(domain_, record, 0U);
                record.first_round_output =
                    cmd05::first_round_output(representative);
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
            const std::size_t global_size = work.size() * kWorkItemsPerRecord;
            const FibreSearchOperation operation{
                device_work.get(), pair_choices_.get(), round_rotations_.get(),
                round_modes_.get(), device_target.get(),
                device_match_count.get(), device_matches.get(),
            };
            queue_.submit(FibreCommandGroup(operation, global_size));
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

    NativeDevice device_;
    std::shared_ptr<AsyncErrors> asynchronous_errors_;
    sycl::queue queue_;
    gpu::FibreDomain domain_;
    DeviceMemory<std::uint16_t> pair_choices_;
    DeviceMemory<std::uint8_t> round_rotations_;
    DeviceMemory<std::uint8_t> round_modes_;
    std::string fingerprint_;
};

SyclBackend::SyclBackend(std::uint32_t provider_index) try
    : implementation_(std::make_unique<Implementation>(provider_index))
{
} catch (const sycl::exception& error) {
    throw std::runtime_error("create SYCL backend: " + sycl_error(error));
}

SyclBackend::~SyclBackend() = default;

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
