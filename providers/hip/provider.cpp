/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * AMD HIP implementation of GPU-provider ABI v2. This file owns discovery,
 * stable identity, runtime resources, canonical batching, result validation
 * and C ABI error translation. Vendor objects never cross the ABI boundary.
 *
 * The first CMD05 round is evaluated once per fibre by the portable reference
 * before launch. This keeps the initial implementation auditable; on-target
 * profiling will determine whether a preparation kernel is warranted without
 * changing work-record or result semantics.
 */
#include <keysearcher/cmd05.hpp>
#include <keysearcher/gpu_performance_provider.h>
#include <keysearcher/gpu_provider.h>

#include "../../src/gpu/fibre_schedule.hpp"
#include "../../src/gpu/fibre_work.hpp"
#include "../../src/gpu/execution_profiles.hpp"
#include "../../src/gpu/linux_hwmon_telemetry.hpp"
#include "build_identity.hpp"
#include "fingerprint.hpp"
#include "identity.hpp"
#include "kernel.hpp"
#include "performance_variants.hpp"
#include "result_validation.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace keysearcher::hip_provider {
namespace {

constexpr std::string_view kProviderName = "hip";
constexpr std::string_view kProviderVersion = "hip-bitslice-v1";
constexpr std::uint64_t kBenchmarkCandidates = UINT64_C(16777216);
constexpr std::uint32_t kBenchmarkWorkRecords = 4096U;
constexpr std::uint32_t kBenchmarkLaunches = 4U;

/* ABI string and runtime-error utilities. */

class HipError final : public std::runtime_error {
public:
    HipError(std::string_view operation, hipError_t status)
        : std::runtime_error(std::string(operation) + " (hip_status=" +
                             std::to_string(static_cast<int>(status)) + "): " +
                             hipGetErrorString(status))
    {
    }
};

void check_hip(hipError_t status, std::string_view operation)
{
    if (status != hipSuccess) {
        throw HipError(operation, status);
    }
}

bool copy_output(char* destination, std::size_t capacity,
                 std::string_view value)
{
    if (destination == nullptr || capacity == 0U || value.size() >= capacity) {
        return false;
    }
    std::memcpy(destination, value.data(), value.size());
    destination[value.size()] = '\0';
    return true;
}

void write_error(char* destination, std::size_t capacity,
                 std::string_view value)
{
    if (destination == nullptr || capacity == 0U) {
        return;
    }
    const std::size_t count = std::min(capacity - 1U, value.size());
    std::memcpy(destination, value.data(), count);
    destination[count] = '\0';
}

std::string stable_id(const hipDeviceProp_t& properties)
{
    std::array<std::uint8_t, 16U> uuid{};
    static_assert(sizeof(properties.uuid.bytes) == uuid.size());
    for (std::size_t index = 0U; index < uuid.size(); ++index) {
        uuid[index] = static_cast<std::uint8_t>(properties.uuid.bytes[index]);
    }
    return device_stable_id(
        uuid,
        static_cast<unsigned>(properties.pciDomainID),
        static_cast<unsigned>(properties.pciBusID),
        static_cast<unsigned>(properties.pciDeviceID));
}

struct DeviceDescription {
    std::uint32_t runtime_index;
    hipDeviceProp_t properties;
    std::string stable_id;
};

std::vector<DeviceDescription> discover_devices()
{
    int count = 0;
    const hipError_t status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice) {
        (void)hipGetLastError();
        return {};
    }
    check_hip(status, "enumerate HIP devices");
    if (count < 0) {
        throw std::runtime_error("HIP returned a negative device count");
    }

    std::vector<DeviceDescription> devices;
    devices.reserve(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        hipDeviceProp_t properties{};
        check_hip(hipGetDeviceProperties(&properties, index),
                  "inspect HIP device");
        devices.push_back(DeviceDescription{
            static_cast<std::uint32_t>(index), properties,
            stable_id(properties),
        });
    }
    return devices;
}

const std::vector<DeviceDescription>& device_snapshot()
{
    /* ABI ordinals and provider_device_index values must describe one stable
     * view. Re-enumerating independently for each call could bind a saved
     * index to another GPU after hotplug or runtime reordering. */
    static const std::vector<DeviceDescription> devices = discover_devices();
    return devices;
}

void select_device(std::uint32_t runtime_index,
                   std::string_view expected_stable_id)
{
    check_hip(hipSetDevice(static_cast<int>(runtime_index)),
              "select HIP device");
    hipDeviceProp_t current{};
    check_hip(hipGetDeviceProperties(
                  &current, static_cast<int>(runtime_index)),
              "recheck HIP device identity");
    if (stable_id(current) != expected_stable_id) {
        throw std::runtime_error(
            "HIP device index no longer identifies the enumerated GPU");
    }
}

std::uint32_t runtime_version()
{
    int version = 0;
    check_hip(hipRuntimeGetVersion(&version), "read HIP runtime version");
    return static_cast<std::uint32_t>(version);
}

std::uint32_t driver_version()
{
    int version = 0;
    check_hip(hipDriverGetVersion(&version), "read HIP driver version");
    return static_cast<std::uint32_t>(version);
}

/* HIP resource ownership. Resources are released in reverse construction
 * order, before the selected device's stream is destroyed. */

class HipStream {
public:
    HipStream()
    {
        check_hip(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
                  "create HIP stream");
    }

    ~HipStream()
    {
        if (stream_ != nullptr) {
            (void)hipStreamDestroy(stream_);
        }
    }

    HipStream(const HipStream&) = delete;
    HipStream& operator=(const HipStream&) = delete;

    hipStream_t get() const noexcept { return stream_; }

private:
    hipStream_t stream_ = nullptr;
};

class HipEvent {
public:
    HipEvent()
    {
        check_hip(hipEventCreate(&event_), "create HIP timing event");
    }

    ~HipEvent()
    {
        if (event_ != nullptr) {
            (void)hipEventDestroy(event_);
        }
    }

    HipEvent(const HipEvent&) = delete;
    HipEvent& operator=(const HipEvent&) = delete;

    void record(hipStream_t stream)
    {
        check_hip(hipEventRecord(event_, stream), "record HIP timing event");
    }

    static std::uint64_t elapsed_nanoseconds(
        const HipEvent& started, const HipEvent& completed)
    {
        float milliseconds = 0.0F;
        check_hip(
            hipEventElapsedTime(
                &milliseconds, started.event_, completed.event_),
            "read HIP event time");
        if (!(milliseconds > 0.0F)) {
            throw std::runtime_error("HIP kernel event clock did not advance");
        }
        return static_cast<std::uint64_t>(
            std::llround(static_cast<double>(milliseconds) * 1000000.0));
    }

private:
    hipEvent_t event_ = nullptr;
};

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count)
    {
        if (count == 0U || count >
                std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::invalid_argument("invalid HIP allocation element count");
        }
        check_hip(hipMalloc(reinterpret_cast<void**>(&data_),
                            count * sizeof(T)),
                  "allocate HIP device buffer");
    }

    ~DeviceBuffer()
    {
        if (data_ != nullptr) {
            (void)hipFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const noexcept { return data_; }

private:
    T* data_ = nullptr;
};

class CallbackFailure final : public std::runtime_error {
public:
    explicit CallbackFailure(std::string operation)
        : std::runtime_error(std::move(operation) + " callback failed")
    {
    }
};

/* Canonical work scheduling, launch completion and independent result checks. */

class HipDevice {
public:
    struct SearchTiming {
        std::uint64_t device_nanoseconds = 0U;
        std::uint32_t launch_count = 0U;
    };

    struct SearchEvidence {
        std::uint64_t candidates_tested;
        std::uint64_t candidates_found;
    };

    explicit HipDevice(
        const DeviceDescription& description,
        KernelVariant kernel_variant = kProductionKernel,
        std::string_view variant_id = {})
        : runtime_index_(description.runtime_index),
          properties_(description.properties),
          stable_id_(description.stable_id),
          domain_(gpu::build_fibre_domain(gpu::full_byte_positions())),
          kernel_variant_(kernel_variant), variant_id_(variant_id)
    {
        select();
        stream_ = std::make_unique<HipStream>();
    }

    std::string fingerprint() const
    {
        int runtime_version = 0;
        check_hip(hipRuntimeGetVersion(&runtime_version),
                  "read HIP runtime version");
        /* Hash all variable-length configuration fields into a versioned,
         * fixed-size value which always fits the node-visible ABI field. */
        std::string build_identity(provider_build_id());
        if (!variant_id_.empty()) {
            build_identity += ".variant-";
            build_identity += variant_id_;
        }
        const std::string fingerprint = configuration_fingerprint(
            kProviderVersion, build_identity,
            static_cast<std::uint32_t>(runtime_version),
            properties_.gcnArchName, 128U);
        if (fingerprint.size() >= KEYSEARCHER_GPU_VERSION_CAPACITY) {
            throw std::runtime_error(
                "HIP configuration fingerprint exceeds ABI capacity");
        }
        return fingerprint;
    }

    std::uint64_t benchmark()
    {
        return benchmark_sample(false).candidates_per_second;
    }

    struct BenchmarkSample {
        std::uint64_t candidates_per_second;
        std::uint64_t candidates_tested;
        std::uint64_t wall_time_nanoseconds;
        std::uint64_t device_time_nanoseconds;
        std::uint32_t launch_count;
    };

    BenchmarkSample detailed_benchmark()
    {
        return benchmark_sample(true);
    }

private:
    BenchmarkSample benchmark_sample(bool collect_device_time);

public:
    std::optional<gpu::LinuxHwmonTelemetry> telemetry() const
    {
        return gpu::read_linux_hwmon_telemetry(gpu::PciAddress{
            static_cast<std::uint32_t>(properties_.pciDomainID),
            static_cast<std::uint32_t>(properties_.pciBusID),
            static_cast<std::uint32_t>(properties_.pciDeviceID), 0U});
    }

    SearchEvidence search(std::uint64_t first_group, std::uint64_t end_group,
                          const std::array<std::uint8_t, 8U>& target,
                          const keysearcher_gpu_callbacks_v2& callbacks,
                          SearchTiming* timing = nullptr)
    {
        if (end_group < first_group || end_group > domain_.group_count) {
            throw std::out_of_range("HIP search fibre interval is invalid");
        }
        if (first_group == end_group) {
            return {0U, 0U};
        }
        select();

        DeviceBuffer<gpu::FibreWork> device_work(
            static_cast<std::size_t>(
                gpu::kHipExecutionProfile.maximum_work_records));
        DeviceBuffer<std::uint16_t> device_pairs(domain_.pair_choices.size());
        DeviceBuffer<std::uint8_t> device_target(target.size());
        DeviceBuffer<std::uint64_t> device_match_count(1U);
        DeviceBuffer<gpu::FibreMatch> device_matches(gpu::kFibreMatchCapacity);

        copy_to_device(device_pairs.get(), domain_.pair_choices.data(),
                       domain_.pair_choices.size(), "copy HIP pair choices");
        copy_to_device(device_target.get(), target.data(), target.size(),
                       "copy HIP target");

        std::vector<gpu::FibreWork> work;
        work.reserve(static_cast<std::size_t>(
            gpu::kHipExecutionProfile.maximum_work_records));
        std::vector<gpu::FibreMatch> matches(gpu::kFibreMatchCapacity);
        gpu::FibreWorkSource source(domain_, first_group,
                                    end_group - first_group);
        std::uint64_t candidates_tested = 0U;
        std::uint64_t candidates_found = 0U;
        std::uint64_t reported_groups = 0U;
        std::uint64_t prepared_group =
            std::numeric_limits<std::uint64_t>::max();
        std::uint8_t prepared_first_round = 0U;
        std::unique_ptr<HipEvent> kernel_started;
        std::unique_ptr<HipEvent> kernel_completed;
        if (timing != nullptr) {
            kernel_started = std::make_unique<HipEvent>();
            kernel_completed = std::make_unique<HipEvent>();
        }

        for (;;) {
            work.clear();
            std::uint64_t launch_candidates = 0U;
            while (work.size() <
                       gpu::kHipExecutionProfile.maximum_work_records &&
                   launch_candidates <
                       gpu::kHipExecutionProfile.maximum_candidates) {
                const std::uint64_t remaining =
                    gpu::kHipExecutionProfile.maximum_candidates -
                    launch_candidates;
                gpu::FibreWork item{};
                if (!source.next(&item, static_cast<std::uint32_t>(remaining))) {
                    break;
                }
                if (item.group != prepared_group) {
                    const cmd05::Key representative =
                        gpu::key_for_work_candidate(domain_, item, 0U);
                    prepared_first_round =
                        cmd05::first_round_output(representative);
                    prepared_group = item.group;
                }
                item.first_round_output = prepared_first_round;
                launch_candidates += item.candidate_count;
                work.push_back(item);
            }
            if (work.empty()) {
                break;
            }

            copy_to_device(device_work.get(), work.data(), work.size(),
                           "copy HIP work records");
            check_hip(hipMemsetAsync(device_match_count.get(), 0,
                                     sizeof(std::uint64_t), stream_->get()),
                      "clear HIP match count");
            if (timing != nullptr) {
                kernel_started->record(stream_->get());
            }
            launch_bitslice_search(
                device_work.get(), work.size(), device_pairs.get(),
                device_target.get(), device_match_count.get(),
                device_matches.get(), stream_->get(), kernel_variant_);
            check_hip(hipGetLastError(), "launch HIP bitslice search");
            if (timing != nullptr) {
                kernel_completed->record(stream_->get());
            }

            std::uint64_t match_count = 0U;
            copy_from_device(&match_count, device_match_count.get(), 1U,
                             "copy HIP match count");
            check_hip(hipStreamSynchronize(stream_->get()),
                      "synchronize HIP search");
            if (timing != nullptr) {
                const std::uint64_t elapsed = HipEvent::elapsed_nanoseconds(
                    *kernel_started, *kernel_completed);
                if (elapsed >
                    std::numeric_limits<std::uint64_t>::max() -
                        timing->device_nanoseconds) {
                    throw std::overflow_error(
                        "HIP kernel event time accumulation overflowed");
                }
                timing->device_nanoseconds += elapsed;
                ++timing->launch_count;
            }
            if (match_count > gpu::kFibreMatchCapacity) {
                throw std::runtime_error(
                    "HIP match buffer exhausted; partial results rejected");
            }
            if (match_count != 0U) {
                copy_from_device(matches.data(), device_matches.get(),
                                 static_cast<std::size_t>(match_count),
                                 "copy HIP matches");
                check_hip(hipStreamSynchronize(stream_->get()),
                          "synchronize HIP match copy");
                candidates_found += validate_and_report_matches(
                    work, matches.data(), match_count, callbacks);
            }
            candidates_tested += launch_candidates;
            const std::uint64_t completed_groups = source.completed_groups();
            if (callbacks.progress != nullptr &&
                completed_groups > reported_groups) {
                if (callbacks.progress(callbacks.context, completed_groups) !=
                    KEYSEARCHER_GPU_STATUS_OK) {
                    throw CallbackFailure("progress");
                }
                reported_groups = completed_groups;
            }
            if (callbacks.batch_complete != nullptr &&
                callbacks.batch_complete(callbacks.context) !=
                    KEYSEARCHER_GPU_STATUS_OK) {
                throw CallbackFailure("batch completion");
            }
        }

        return {candidates_tested, candidates_found};
    }

private:
    static keysearcher_gpu_status discard_candidate(void*, const std::uint8_t[7])
    {
        return KEYSEARCHER_GPU_STATUS_OK;
    }

    void select() const
    {
        select_device(runtime_index_, stable_id_);
    }

    template <typename T>
    void copy_to_device(T* destination, const T* source, std::size_t count,
                        std::string_view operation)
    {
        check_hip(hipMemcpyAsync(destination, source, count * sizeof(T),
                                 hipMemcpyHostToDevice, stream_->get()),
                  operation);
    }

    template <typename T>
    void copy_from_device(T* destination, const T* source, std::size_t count,
                          std::string_view operation)
    {
        check_hip(hipMemcpyAsync(destination, source, count * sizeof(T),
                                 hipMemcpyDeviceToHost, stream_->get()),
                  operation);
    }

    std::uint64_t validate_and_report_matches(
        const std::vector<gpu::FibreWork>& work, gpu::FibreMatch* matches,
        std::uint64_t match_count,
        const keysearcher_gpu_callbacks_v2& callbacks) const
    {
        const std::vector<cmd05::Key> keys = validate_matches(
            domain_, work, matches, match_count);
        for (const cmd05::Key& key : keys) {
            if (callbacks.candidate(callbacks.context, key.data()) !=
                KEYSEARCHER_GPU_STATUS_OK) {
                throw CallbackFailure("candidate");
            }
        }
        return match_count;
    }

    std::uint32_t runtime_index_;
    hipDeviceProp_t properties_{};
    std::string stable_id_;
    gpu::FibreDomain domain_;
    KernelVariant kernel_variant_;
    std::string variant_id_;
    std::unique_ptr<HipStream> stream_;
};

HipDevice::BenchmarkSample HipDevice::benchmark_sample(
    bool collect_device_time)
{
    const std::uint64_t group = gpu::canonical_group_number(
        255U, 255U, 255U, 0U);
    const std::array<std::uint8_t, 8U> target = {
        0xFFU, 0xFFU, 0xFFU, 0xFFU,
        0xFFU, 0xFFU, 0xFFU, 0xFFU,
    };
    const keysearcher_gpu_callbacks_v2 callbacks{
        sizeof(keysearcher_gpu_callbacks_v2), nullptr,
        discard_candidate, nullptr, nullptr,
    };
    SearchTiming timing;
    SearchTiming* timing_output = collect_device_time ? &timing : nullptr;
    const auto start = std::chrono::steady_clock::now();
    const SearchEvidence evidence = search(group, group + 1U, target,
                                           callbacks, timing_output);
    const auto nanoseconds = std::chrono::duration_cast<
        std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
                                 .count();
    if (nanoseconds <= 0) {
        throw std::runtime_error("HIP benchmark clock did not advance");
    }
    const std::uint64_t wall_nanoseconds =
        static_cast<std::uint64_t>(nanoseconds);
    const std::uint64_t rate = evidence.candidates_tested *
        UINT64_C(1000000000) / wall_nanoseconds;
    return BenchmarkSample{
        rate == 0U ? 1U : rate,
        evidence.candidates_tested,
        wall_nanoseconds,
        timing.device_nanoseconds,
        timing.launch_count,
    };
}

const DeviceDescription& selected_device(std::uint32_t runtime_index)
{
    const std::vector<DeviceDescription>& devices = device_snapshot();
    auto selected = devices.begin();
    while (selected != devices.end() &&
           selected->runtime_index != runtime_index) {
        ++selected;
    }
    if (selected == devices.end()) {
        throw std::out_of_range("HIP device index is unavailable");
    }
    return *selected;
}

std::string device_error(const std::exception& cause)
{
    return "HIP device operation failed: " + std::string(cause.what());
}

/* GPU-provider ABI v2 operations. Every exception is translated before it can
 * cross the C boundary. */

keysearcher_gpu_status enumerate_device(
    std::uint32_t ordinal, keysearcher_gpu_device_info_v1* output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity, "invalid HIP device output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const std::vector<DeviceDescription>& devices = device_snapshot();
        if (ordinal >= devices.size()) {
            return KEYSEARCHER_GPU_STATUS_END;
        }
        const DeviceDescription& device = devices[ordinal];
        if (!copy_output(output->stable_id, sizeof(output->stable_id),
                         device.stable_id) ||
            !copy_output(output->display_name, sizeof(output->display_name),
                         device.properties.name)) {
            throw std::runtime_error("HIP device identity exceeds ABI capacity");
        }
        output->provider_device_index = device.runtime_index;
        output->compute_major =
            static_cast<std::uint32_t>(device.properties.major);
        output->compute_minor =
            static_cast<std::uint32_t>(device.properties.minor);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status create_device(
    std::uint32_t runtime_index, void** output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr) {
        write_error(error, error_capacity, "HIP device handle output is null");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *output = nullptr;
    try {
        *output = new HipDevice(selected_device(runtime_index));
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status enumerate_performance_variant(
    std::uint32_t runtime_index, std::uint32_t ordinal,
    keysearcher_gpu_performance_variant_v1* output,
    char* error, std::size_t error_capacity)
{
    if (output == nullptr || output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity,
                    "invalid HIP performance-variant output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        (void)selected_device(runtime_index);
        if (ordinal >= kPerformanceVariants.size()) {
            return KEYSEARCHER_GPU_STATUS_END;
        }
        const PerformanceVariant& variant = kPerformanceVariants[ordinal];
        if (!copy_output(output->id, sizeof(output->id), variant.id) ||
            !copy_output(output->display_name, sizeof(output->display_name),
                         variant.display_name)) {
            throw std::runtime_error(
                "HIP performance-variant identity exceeds ABI capacity");
        }
        output->flags = variant.production
            ? KEYSEARCHER_GPU_PERFORMANCE_VARIANT_PRODUCTION : 0U;
        output->work_group_size = variant.work_group_size;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::out_of_range& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status create_performance_variant_device(
    std::uint32_t runtime_index, const char* variant_id, void** output,
    char* error, std::size_t error_capacity)
{
    if (variant_id == nullptr || output == nullptr) {
        write_error(error, error_capacity,
                    "invalid HIP performance-variant device request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *output = nullptr;
    try {
        const std::optional<PerformanceVariant> variant =
            find_performance_variant(variant_id);
        if (!variant) {
            throw std::invalid_argument(
                "unknown HIP performance-variant ID");
        }
        const std::string_view fingerprint_variant = variant->production
            ? std::string_view{} : variant->id;
        *output = new HipDevice(
            selected_device(runtime_index), variant->kernel,
            fingerprint_variant);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::invalid_argument& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::out_of_range& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status describe_performance_variant(
    std::uint32_t runtime_index, const char* variant_id,
    keysearcher_gpu_performance_resources_v2* output,
    char* error, std::size_t error_capacity)
{
    if (variant_id == nullptr || output == nullptr ||
        output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity,
                    "invalid HIP performance-resource request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const std::optional<PerformanceVariant> variant =
            find_performance_variant(variant_id);
        if (!variant) {
            throw std::invalid_argument(
                "unknown HIP performance-variant ID");
        }
        const DeviceDescription& device = selected_device(runtime_index);
        select_device(device.runtime_index, device.stable_id);
        const KernelResources resources = query_kernel_resources(variant->kernel);
        if (!copy_output(
                output->architecture, sizeof(output->architecture),
                device.properties.gcnArchName)) {
            throw std::runtime_error(
                "HIP architecture exceeds performance ABI capacity");
        }
        output->available_fields =
            KEYSEARCHER_GPU_RESOURCE_ARCHITECTURE |
            KEYSEARCHER_GPU_RESOURCE_RUNTIME_VERSION |
            KEYSEARCHER_GPU_RESOURCE_DRIVER_VERSION |
            KEYSEARCHER_GPU_RESOURCE_COMPUTE_UNITS |
            KEYSEARCHER_GPU_RESOURCE_WAVEFRONT_SIZE |
            KEYSEARCHER_GPU_RESOURCE_REGISTERS |
            KEYSEARCHER_GPU_RESOURCE_PRIVATE_MEMORY |
            KEYSEARCHER_GPU_RESOURCE_STATIC_SHARED_MEMORY |
            KEYSEARCHER_GPU_RESOURCE_DYNAMIC_SHARED_MEMORY |
            KEYSEARCHER_GPU_RESOURCE_MAXIMUM_THREADS |
            KEYSEARCHER_GPU_RESOURCE_ACTIVE_WORK_GROUPS |
            KEYSEARCHER_GPU_RESOURCE_BENCHMARK_WORKLOAD;
        output->runtime_version = runtime_version();
        output->driver_version = driver_version();
        output->compute_unit_count = static_cast<std::uint32_t>(
            device.properties.multiProcessorCount);
        output->wavefront_size =
            static_cast<std::uint32_t>(device.properties.warpSize);
        output->registers_per_work_item =
            resources.registers_per_work_item;
        output->private_memory_bytes_per_work_item =
            resources.private_memory_bytes_per_work_item;
        output->static_shared_memory_bytes_per_work_group =
            resources.static_shared_memory_bytes_per_work_group;
        output->dynamic_shared_memory_bytes_per_work_group =
            resources.dynamic_shared_memory_bytes_per_work_group;
        output->maximum_threads_per_work_group =
            resources.maximum_threads_per_work_group;
        output->maximum_active_work_groups_per_compute_unit =
            resources.maximum_active_work_groups_per_compute_unit;
        output->benchmark_candidates = kBenchmarkCandidates;
        output->benchmark_work_records = kBenchmarkWorkRecords;
        output->benchmark_launches = kBenchmarkLaunches;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::invalid_argument& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::out_of_range& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, device_error(cause));
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

void destroy_device(void* handle)
{
    delete static_cast<HipDevice*>(handle);
}

keysearcher_gpu_status configuration_fingerprint(
    void* handle, char* output, std::size_t output_capacity,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr) {
        write_error(error, error_capacity, "HIP device handle is null");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        if (!copy_output(output, output_capacity,
                         static_cast<HipDevice*>(handle)->fingerprint())) {
            throw std::invalid_argument("invalid HIP fingerprint output");
        }
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::invalid_argument& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, device_error(cause));
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status benchmark_device(
    void* handle, std::uint64_t* rate,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || rate == nullptr) {
        write_error(error, error_capacity, "invalid HIP benchmark output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        *rate = static_cast<HipDevice*>(handle)->benchmark();
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, device_error(cause));
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status benchmark_performance_variant(
    void* handle, keysearcher_gpu_performance_sample_v2* output,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || output == nullptr ||
        output->struct_size < sizeof(*output)) {
        write_error(error, error_capacity,
                    "invalid HIP detailed benchmark output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const HipDevice::BenchmarkSample sample =
            static_cast<HipDevice*>(handle)->detailed_benchmark();
        if (sample.candidates_tested != kBenchmarkCandidates ||
            sample.launch_count != kBenchmarkLaunches) {
            throw std::runtime_error(
                "HIP benchmark workload disagrees with its declared shape");
        }
        output->available_fields =
            KEYSEARCHER_GPU_PERFORMANCE_SAMPLE_DEVICE_TIME;
        output->candidates_tested = sample.candidates_tested;
        output->wall_time_nanoseconds = sample.wall_time_nanoseconds;
        output->device_time_nanoseconds = sample.device_time_nanoseconds;
        output->launch_count = sample.launch_count;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, device_error(cause));
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status search_device(
    void* handle, const keysearcher_gpu_search_request_v1* request,
    const keysearcher_gpu_callbacks_v2* callbacks,
    keysearcher_gpu_search_result_v1* result,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || request == nullptr || callbacks == nullptr ||
        result == nullptr || request->struct_size < sizeof(*request) ||
        callbacks->struct_size < sizeof(*callbacks) ||
        result->struct_size < sizeof(*result) ||
        callbacks->candidate == nullptr) {
        write_error(error, error_capacity, "invalid HIP search request");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        std::array<std::uint8_t, 8U> target{};
        std::copy(std::begin(request->target), std::end(request->target),
                  target.begin());
        const HipDevice::SearchEvidence evidence =
            static_cast<HipDevice*>(handle)->search(
                request->first_group, request->end_group, target, *callbacks);
        result->candidates_tested = evidence.candidates_tested;
        result->candidates_found = evidence.candidates_found;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (const CallbackFailure& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    } catch (const std::out_of_range& cause) {
        write_error(error, error_capacity, cause.what());
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, device_error(cause));
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

keysearcher_gpu_status telemetry_device(
    void* handle, keysearcher_gpu_telemetry_v2* telemetry,
    char* error, std::size_t error_capacity)
{
    if (handle == nullptr || telemetry == nullptr ||
        telemetry->struct_size < sizeof(*telemetry)) {
        write_error(error, error_capacity, "invalid HIP telemetry output");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    try {
        const std::optional<gpu::LinuxHwmonTelemetry> sample =
            static_cast<HipDevice*>(handle)->telemetry();
        telemetry->available_fields = 0U;
        if (!sample) {
            return KEYSEARCHER_GPU_STATUS_END;
        }
        if (sample->temperature_millidegrees_celsius) {
            telemetry->available_fields |=
                KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE;
            telemetry->temperature_millidegrees_celsius =
                *sample->temperature_millidegrees_celsius;
        }
        if (sample->power_milliwatts) {
            telemetry->available_fields |= KEYSEARCHER_GPU_TELEMETRY_POWER;
            telemetry->power_milliwatts = *sample->power_milliwatts;
        }
        if (sample->utilization_permille) {
            telemetry->available_fields |=
                KEYSEARCHER_GPU_TELEMETRY_UTILIZATION;
            telemetry->utilization_permille = *sample->utilization_permille;
        }
        return telemetry->available_fields == 0U
            ? KEYSEARCHER_GPU_STATUS_END : KEYSEARCHER_GPU_STATUS_OK;
    } catch (const std::exception& cause) {
        write_error(error, error_capacity, device_error(cause));
        return KEYSEARCHER_GPU_STATUS_RUNTIME_ERROR;
    }
}

}  // namespace
}  // namespace keysearcher::hip_provider

extern "C" __attribute__((visibility("default"))) keysearcher_gpu_status
keysearcher_gpu_provider_query(
    std::uint32_t requested_abi, keysearcher_gpu_provider_v2* provider,
    std::size_t table_size, char* error, std::size_t error_capacity)
{
    using namespace keysearcher::hip_provider;
    if (requested_abi != KEYSEARCHER_GPU_PROVIDER_ABI_V2 ||
        provider == nullptr || table_size < sizeof(*provider)) {
        write_error(error, error_capacity,
                    "HIP provider does not support requested ABI");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    *provider = keysearcher_gpu_provider_v2{
        sizeof(*provider), KEYSEARCHER_GPU_PROVIDER_ABI_V2,
        kProviderName.data(), kProviderVersion.data(), enumerate_device,
        create_device, destroy_device, configuration_fingerprint,
        benchmark_device, search_device, telemetry_device,
    };
    return KEYSEARCHER_GPU_STATUS_OK;
}

extern "C" __attribute__((visibility("default"))) keysearcher_gpu_status
keysearcher_gpu_performance_provider_query(
    std::uint32_t requested_abi, void* provider_output,
    std::size_t table_size, char* error, std::size_t error_capacity)
{
    using namespace keysearcher::hip_provider;
    if (provider_output == nullptr) {
        write_error(error, error_capacity,
                    "HIP provider does not support requested performance ABI");
        return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
    }
    if (requested_abi == KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2 &&
        table_size >= sizeof(keysearcher_gpu_performance_provider_v2)) {
        *static_cast<keysearcher_gpu_performance_provider_v2*>(
            provider_output) = keysearcher_gpu_performance_provider_v2{
                sizeof(keysearcher_gpu_performance_provider_v2),
                KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V2,
                enumerate_performance_variant,
                create_performance_variant_device,
                describe_performance_variant,
                benchmark_performance_variant,
            };
        return KEYSEARCHER_GPU_STATUS_OK;
    }
    if (requested_abi == KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1 &&
        table_size >= sizeof(keysearcher_gpu_performance_provider_v1)) {
        *static_cast<keysearcher_gpu_performance_provider_v1*>(
            provider_output) = keysearcher_gpu_performance_provider_v1{
                sizeof(keysearcher_gpu_performance_provider_v1),
                KEYSEARCHER_GPU_PERFORMANCE_PROVIDER_ABI_V1,
                enumerate_performance_variant,
                create_performance_variant_device,
            };
        return KEYSEARCHER_GPU_STATUS_OK;
    }
    write_error(error, error_capacity,
                "HIP provider does not support requested performance ABI");
    return KEYSEARCHER_GPU_STATUS_INVALID_ARGUMENT;
}
