/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Validate and adapt provider-owned GPU devices. All buffers passed to a
 * provider are bounded and caller-owned. Candidate bytes, result counts and
 * checkpoint progress are independently checked before crossing into worker
 * state. Callback exceptions are captured on the host side and rethrown only
 * after control returns across the C boundary.
 */
#include "gpu_provider_adapter.hpp"

#include "gpu_duty_cycle.hpp"
#ifdef KEYSEARCHER_HAVE_PLATFORM
#include "platform.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace keysearcher {
namespace {

constexpr std::size_t kErrorCapacity = 512U;
constexpr std::uint32_t kMaximumProviderDevices = 256U;
constexpr std::uint32_t kMaximumPerformanceVariants = 32U;

using CreateVariantDevice = keysearcher_gpu_status (*)(
    std::uint32_t, const char*, void**, char*, std::size_t);
using BenchmarkVariant = keysearcher_gpu_status (*)(
    void*, keysearcher_gpu_performance_sample_v2*, char*, std::size_t);

bool resource_available(
    const keysearcher_gpu_performance_resources_v2& resources,
    std::uint32_t field)
{
    return (resources.available_fields & field) != 0U;
}

std::string bounded_string(const char* value, std::size_t capacity,
                           std::string_view field)
{
    if (value == nullptr) {
        throw std::runtime_error(std::string(field) + " is null");
    }
    const void* terminator = std::memchr(value, '\0', capacity);
    if (terminator == nullptr) {
        throw std::runtime_error(std::string(field) + " is not NUL-terminated");
    }
    return std::string(value);
}

std::string provider_error(const std::array<char, kErrorCapacity>& error,
                           std::string_view operation,
                           keysearcher_gpu_status status)
{
    const std::string detail = bounded_string(
        error.data(), error.size(), "provider error buffer");
    if (detail.empty()) {
        return std::string(operation) + " failed (provider_status=" +
               std::to_string(status) + ") without a diagnostic";
    }
    return std::string(operation) + " failed (provider_status=" +
           std::to_string(status) + "): " + detail;
}

struct CallbackContext {
    const CandidateCallback* candidate;
    const ProgressCallback* progress;
    const cmd05::Output* target;
    std::uint64_t maximum_candidates;
    std::uint64_t maximum_groups;
    std::vector<cmd05::Key> validated_candidates;
    std::uint64_t last_progress = 0U;
    std::exception_ptr exception;
    GpuDutyCycleController* duty_cycle;
    const BatchCallback* batch_callback;
};

class InterruptibleGpuWait {
public:
    explicit InterruptibleGpuWait(const BatchCallback& liveness_callback)
        : liveness_callback_(&liveness_callback)
    {
    }

    void operator()(GpuDutyCycleController::Clock::duration duration) const
    {
        /* Long low-duty-cycle waits must not look like a stalled backend. The
         * caller uses this callback to service its watchdog and assignment
         * lease without changing durable search progress. */
#ifdef KEYSEARCHER_HAVE_PLATFORM
        constexpr auto kShutdownPollInterval = std::chrono::milliseconds(50);
#else
        constexpr auto kShutdownPollInterval = std::chrono::seconds(1);
#endif
        constexpr auto kLivenessInterval = std::chrono::seconds(1);
        const auto deadline = GpuDutyCycleController::Clock::now() + duration;
        auto next_liveness = GpuDutyCycleController::Clock::now();
        for (;;) {
#ifdef KEYSEARCHER_HAVE_PLATFORM
            if (platform::shutdown_request() !=
                platform::ShutdownRequest::none) {
                return;
            }
#endif
            const auto now = GpuDutyCycleController::Clock::now();
            if (now >= deadline) {
                return;
            }
            if (*liveness_callback_ && now >= next_liveness) {
                (*liveness_callback_)();
                next_liveness = now + kLivenessInterval;
            }
            const auto poll = std::chrono::duration_cast<
                GpuDutyCycleController::Clock::duration>(kShutdownPollInterval);
            std::this_thread::sleep_for(std::min(deadline - now, poll));
        }
    }

private:
    const BatchCallback* liveness_callback_;
};

keysearcher_gpu_status forward_candidate(
    void* opaque, const uint8_t candidate_bytes[7]) noexcept
{
    auto& context = *static_cast<CallbackContext*>(opaque);
    try {
        if (context.exception) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        if (candidate_bytes == nullptr) {
            throw std::runtime_error("GPU provider returned a null candidate");
        }
        cmd05::Key candidate{};
        std::copy_n(candidate_bytes, candidate.size(), candidate.begin());
        if (!cmd05::verifies(candidate, *context.target)) {
            throw std::runtime_error(
                "GPU provider returned a candidate rejected by the reference verifier");
        }
        if (static_cast<std::uint64_t>(context.validated_candidates.size()) >=
            context.maximum_candidates) {
            throw std::runtime_error(
                "GPU provider returned more candidates than the search interval contains");
        }
        if (std::find(context.validated_candidates.begin(),
                      context.validated_candidates.end(), candidate) !=
            context.validated_candidates.end()) {
            throw std::runtime_error(
                "GPU provider returned a duplicate candidate");
        }
        context.validated_candidates.push_back(candidate);
        (*context.candidate)(candidate);
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (...) {
        context.exception = std::current_exception();
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
}

keysearcher_gpu_status forward_progress(
    void* opaque, uint64_t groups_completed) noexcept
{
    auto& context = *static_cast<CallbackContext*>(opaque);
    try {
        if (context.exception) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        if (groups_completed <= context.last_progress ||
            groups_completed > context.maximum_groups) {
            throw std::runtime_error(
                "GPU provider progress is not strictly increasing or exceeds "
                "the search interval");
        }
        (*context.progress)(groups_completed);
        context.last_progress = groups_completed;
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (...) {
        context.exception = std::current_exception();
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
}

keysearcher_gpu_status forward_batch_complete(void* opaque) noexcept
{
    auto& context = *static_cast<CallbackContext*>(opaque);
    try {
        if (context.exception) {
            return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
        }
        if (context.duty_cycle != nullptr) {
            context.duty_cycle->batch_complete();
        }
        if (context.batch_callback != nullptr && *context.batch_callback) {
            (*context.batch_callback)();
        }
        return KEYSEARCHER_GPU_STATUS_OK;
    } catch (...) {
        context.exception = std::current_exception();
        return KEYSEARCHER_GPU_STATUS_CALLBACK_ERROR;
    }
}

class ProviderBackend final : public GpuPerformanceBackend {
public:
    ProviderBackend(const keysearcher_gpu_provider_v2& provider,
                    unsigned device_index, unsigned duty_cycle_percent,
                    std::shared_ptr<void> library_lifetime = {},
                    CreateVariantDevice create_variant = nullptr,
                    std::string variant_id = {},
                    BenchmarkVariant benchmark_variant = nullptr)
        : library_lifetime_(std::move(library_lifetime)), provider_(provider),
          duty_cycle_percent_(duty_cycle_percent),
          benchmark_variant_(benchmark_variant)
    {
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = create_variant == nullptr
            ? provider_.create_device(
                  device_index, &handle_, error.data(), error.size())
            : create_variant(
                  device_index, variant_id.c_str(), &handle_, error.data(),
                  error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK || handle_ == nullptr) {
            throw std::runtime_error(
                provider_error(error, "create GPU device", status));
        }
        try {
            std::array<char, KEYSEARCHER_GPU_VERSION_CAPACITY> fingerprint{};
            error.fill('\0');
            const keysearcher_gpu_status fingerprint_status =
                provider_.configuration_fingerprint(
                    handle_, fingerprint.data(), fingerprint.size(), error.data(),
                    error.size());
            if (fingerprint_status != KEYSEARCHER_GPU_STATUS_OK) {
                throw std::runtime_error(provider_error(
                    error, "read GPU configuration fingerprint",
                    fingerprint_status));
            }
            configuration_fingerprint_ = bounded_string(
                fingerprint.data(), fingerprint.size(),
                "configuration fingerprint");
        } catch (...) {
            provider_.destroy_device(handle_);
            handle_ = nullptr;
            throw;
        }
    }

    ~ProviderBackend() override
    {
        if (handle_ != nullptr) {
            provider_.destroy_device(handle_);
        }
    }

    std::string_view kind() const noexcept override
    {
        return provider_name_;
    }

    std::string_view backend_version() const noexcept override
    {
        return provider_version_;
    }

    std::string_view configuration_fingerprint() const noexcept override
    {
        return configuration_fingerprint_;
    }

    std::uint64_t benchmark() const override
    {
        std::array<char, kErrorCapacity> error{};
        std::uint64_t rate = 0U;
        const keysearcher_gpu_status status = provider_.benchmark(
            handle_, &rate, error.data(), error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK || rate == 0U) {
            throw std::runtime_error(
                provider_error(error, "benchmark GPU device", status));
        }
        return GpuDutyCycleController::sustainable_rate(
            rate, duty_cycle_percent_);
    }

    GpuPerformanceSample capture_performance_sample() const override
    {
        if (benchmark_variant_ == nullptr) {
            return GpuPerformanceSample{
                benchmark(), std::nullopt, std::nullopt, std::nullopt,
                std::nullopt};
        }

        keysearcher_gpu_performance_sample_v2 sample{};
        sample.struct_size = sizeof(sample);
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = benchmark_variant_(
            handle_, &sample, error.data(), error.size());
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            throw std::runtime_error(provider_error(
                error, "capture detailed GPU benchmark", status));
        }
        constexpr std::uint32_t kKnownFields =
            KEYSEARCHER_GPU_PERFORMANCE_SAMPLE_DEVICE_TIME;
        if (sample.struct_size < sizeof(sample) ||
            (sample.available_fields & ~kKnownFields) != 0U ||
            sample.candidates_tested == 0U ||
            sample.wall_time_nanoseconds == 0U ||
            sample.launch_count == 0U ||
            ((sample.available_fields &
              KEYSEARCHER_GPU_PERFORMANCE_SAMPLE_DEVICE_TIME) != 0U &&
             sample.device_time_nanoseconds == 0U)) {
            throw std::runtime_error(
                "GPU provider returned an invalid performance sample");
        }
        constexpr long double kNanosecondsPerSecond = 1000000000.0L;
        const long double exact_rate =
            static_cast<long double>(sample.candidates_tested) *
            kNanosecondsPerSecond /
            static_cast<long double>(sample.wall_time_nanoseconds);
        if (exact_rate < 1.0L ||
            exact_rate > static_cast<long double>(
                             std::numeric_limits<std::uint64_t>::max())) {
            throw std::runtime_error(
                "GPU provider performance sample produced an invalid rate");
        }
        const std::uint64_t rate = static_cast<std::uint64_t>(exact_rate);
        return GpuPerformanceSample{
            rate,
            sample.candidates_tested,
            sample.wall_time_nanoseconds,
            (sample.available_fields &
             KEYSEARCHER_GPU_PERFORMANCE_SAMPLE_DEVICE_TIME) != 0U
                ? std::optional<std::uint64_t>(
                      sample.device_time_nanoseconds)
                : std::nullopt,
            static_cast<unsigned>(sample.launch_count),
        };
    }

    std::optional<GpuTelemetry> gpu_telemetry() const override
    {
        keysearcher_gpu_telemetry_v2 sample{};
        sample.struct_size = sizeof(sample);
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = provider_.telemetry(
            handle_, &sample, error.data(), error.size());
        if (status == KEYSEARCHER_GPU_STATUS_END) {
            return std::nullopt;
        }
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            throw std::runtime_error(
                provider_error(error, "read GPU telemetry", status));
        }
        constexpr std::uint32_t kKnownTelemetryFields =
            KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE |
            KEYSEARCHER_GPU_TELEMETRY_POWER |
            KEYSEARCHER_GPU_TELEMETRY_UTILIZATION;
        if ((sample.available_fields & ~kKnownTelemetryFields) != 0U ||
            ((sample.available_fields &
              KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE) != 0U &&
             (sample.temperature_millidegrees_celsius < -100000 ||
              sample.temperature_millidegrees_celsius > 250000)) ||
            ((sample.available_fields &
              KEYSEARCHER_GPU_TELEMETRY_UTILIZATION) != 0U &&
             sample.utilization_permille > 1000U)) {
            throw std::runtime_error(
                "GPU provider returned invalid telemetry values");
        }
        GpuTelemetry telemetry;
        if ((sample.available_fields &
             KEYSEARCHER_GPU_TELEMETRY_TEMPERATURE) != 0U) {
            telemetry.temperature_celsius =
                static_cast<double>(sample.temperature_millidegrees_celsius) /
                1000.0;
        }
        if ((sample.available_fields & KEYSEARCHER_GPU_TELEMETRY_POWER) != 0U) {
            telemetry.power_watts =
                static_cast<double>(sample.power_milliwatts) / 1000.0;
        }
        if ((sample.available_fields &
             KEYSEARCHER_GPU_TELEMETRY_UTILIZATION) != 0U) {
            telemetry.utilization_percent =
                static_cast<double>(sample.utilization_permille) / 10.0;
        }
        if (!telemetry.temperature_celsius && !telemetry.power_watts &&
            !telemetry.utilization_percent) {
            return std::nullopt;
        }
        return telemetry;
    }

    SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const cmd05::Output& target,
        const CandidateCallback& candidate_callback,
        const ProgressCallback& progress_callback,
        const BatchCallback& batch_callback) const override
    {
        const std::uint64_t expected_candidates =
            cmd05::candidate_count(first_group, end_group);
        GpuDutyCycleController duty_cycle(
            duty_cycle_percent_, GpuDutyCycleController::Clock::now,
            InterruptibleGpuWait(batch_callback));
        keysearcher_gpu_search_request_v1 request{};
        request.struct_size = sizeof(request);
        request.first_group = first_group;
        request.end_group = end_group;
        std::copy(target.begin(), target.end(), request.target);
        CallbackContext context{
            &candidate_callback,
            &progress_callback,
            &target,
            expected_candidates,
            end_group - first_group,
            {},
            0U,
            nullptr,
            duty_cycle_percent_ < 100U ? &duty_cycle : nullptr,
            &batch_callback,
        };
        keysearcher_gpu_callbacks_v2 callbacks{};
        callbacks.struct_size = sizeof(callbacks);
        callbacks.context = &context;
        callbacks.candidate = forward_candidate;
        callbacks.progress = progress_callback ? forward_progress : nullptr;
        callbacks.batch_complete = duty_cycle_percent_ < 100U || batch_callback
            ? forward_batch_complete
            : nullptr;
        keysearcher_gpu_search_result_v1 result{};
        result.struct_size = sizeof(result);
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = provider_.search(
            handle_, &request, &callbacks, &result, error.data(), error.size());
        if (context.exception) {
            std::rethrow_exception(context.exception);
        }
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            throw std::runtime_error(
                provider_error(error, "search GPU interval", status));
        }
        if (result.candidates_tested != expected_candidates) {
            throw std::runtime_error(
                "GPU provider candidate count disagrees with canonical arithmetic");
        }
        if (result.candidates_found != static_cast<std::uint64_t>(
                                           context.validated_candidates.size())) {
            throw std::runtime_error(
                "GPU provider match count disagrees with validated callbacks");
        }
        return SearchResult{result.candidates_tested, result.candidates_found};
    }

    void set_identity()
    {
        provider_name_ = bounded_string(
            provider_.provider_name, KEYSEARCHER_GPU_VERSION_CAPACITY,
            "provider name");
        provider_version_ = bounded_string(
            provider_.provider_version, KEYSEARCHER_GPU_VERSION_CAPACITY,
            "provider version");
    }

private:
    /* Declared first so it is destroyed last, after all provider function
     * pointers and the provider-owned device handle are no longer usable. */
    std::shared_ptr<void> library_lifetime_;
    keysearcher_gpu_provider_v2 provider_;
    void* handle_ = nullptr;
    std::string provider_name_;
    std::string provider_version_;
    std::string configuration_fingerprint_;
    unsigned duty_cycle_percent_;
    BenchmarkVariant benchmark_variant_;
};

GpuPerformanceVariant::Resources describe_performance_variant(
    const keysearcher_gpu_performance_provider_v2& performance,
    unsigned device_index, std::string_view variant_id)
{
    GpuPerformanceVariant::Resources result;
    if (performance.describe_variant == nullptr) {
        return result;
    }

    keysearcher_gpu_performance_resources_v2 resources{};
    resources.struct_size = sizeof(resources);
    std::array<char, kErrorCapacity> error{};
    const std::string id(variant_id);
    const keysearcher_gpu_status status = performance.describe_variant(
        device_index, id.c_str(), &resources, error.data(), error.size());
    if (status != KEYSEARCHER_GPU_STATUS_OK) {
        throw std::runtime_error(provider_error(
            error, "describe GPU performance variant", status));
    }
    constexpr std::uint32_t kKnownFields =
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
    if (resources.struct_size < sizeof(resources) ||
        (resources.available_fields & ~kKnownFields) != 0U) {
        throw std::runtime_error(
            "GPU provider returned invalid performance resources");
    }
    const bool invalid_nonzero_field =
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_RUNTIME_VERSION) &&
         resources.runtime_version == 0U) ||
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_DRIVER_VERSION) &&
         resources.driver_version == 0U) ||
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_COMPUTE_UNITS) &&
         resources.compute_unit_count == 0U) ||
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_WAVEFRONT_SIZE) &&
         resources.wavefront_size == 0U) ||
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_REGISTERS) &&
         resources.registers_per_work_item == 0U) ||
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_MAXIMUM_THREADS) &&
         resources.maximum_threads_per_work_group == 0U) ||
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_ACTIVE_WORK_GROUPS) &&
         resources.maximum_active_work_groups_per_compute_unit == 0U) ||
        (resource_available(
             resources, KEYSEARCHER_GPU_RESOURCE_BENCHMARK_WORKLOAD) &&
         (resources.benchmark_candidates == 0U ||
          resources.benchmark_work_records == 0U ||
          resources.benchmark_launches == 0U));
    if (invalid_nonzero_field) {
        throw std::runtime_error(
            "GPU provider returned zero-valued performance resources");
    }
    if (resource_available(resources, KEYSEARCHER_GPU_RESOURCE_ARCHITECTURE)) {
        result.architecture = bounded_string(
            resources.architecture, sizeof(resources.architecture),
            "GPU performance architecture");
        if (result.architecture->empty()) {
            throw std::runtime_error(
                "GPU provider returned an empty performance architecture");
        }
    }
    if (resource_available(
            resources, KEYSEARCHER_GPU_RESOURCE_RUNTIME_VERSION)) {
        result.runtime_version = resources.runtime_version;
    }
    if (resource_available(
            resources, KEYSEARCHER_GPU_RESOURCE_DRIVER_VERSION)) {
        result.driver_version = resources.driver_version;
    }
    if (resource_available(resources, KEYSEARCHER_GPU_RESOURCE_COMPUTE_UNITS)) {
        result.compute_unit_count = resources.compute_unit_count;
    }
    if (resource_available(resources, KEYSEARCHER_GPU_RESOURCE_WAVEFRONT_SIZE)) {
        result.wavefront_size = resources.wavefront_size;
    }
    if (resource_available(resources, KEYSEARCHER_GPU_RESOURCE_REGISTERS)) {
        result.registers_per_work_item = resources.registers_per_work_item;
    }
    if (resource_available(resources, KEYSEARCHER_GPU_RESOURCE_PRIVATE_MEMORY)) {
        result.private_memory_bytes_per_work_item =
            resources.private_memory_bytes_per_work_item;
    }
    if (resource_available(
            resources, KEYSEARCHER_GPU_RESOURCE_STATIC_SHARED_MEMORY)) {
        result.static_shared_memory_bytes_per_work_group =
            resources.static_shared_memory_bytes_per_work_group;
    }
    if (resource_available(
            resources, KEYSEARCHER_GPU_RESOURCE_DYNAMIC_SHARED_MEMORY)) {
        result.dynamic_shared_memory_bytes_per_work_group =
            resources.dynamic_shared_memory_bytes_per_work_group;
    }
    if (resource_available(resources, KEYSEARCHER_GPU_RESOURCE_MAXIMUM_THREADS)) {
        result.maximum_threads_per_work_group =
            resources.maximum_threads_per_work_group;
    }
    if (resource_available(
            resources, KEYSEARCHER_GPU_RESOURCE_ACTIVE_WORK_GROUPS)) {
        result.maximum_active_work_groups_per_compute_unit =
            resources.maximum_active_work_groups_per_compute_unit;
    }
    if (resource_available(
            resources, KEYSEARCHER_GPU_RESOURCE_BENCHMARK_WORKLOAD)) {
        result.benchmark_candidates = resources.benchmark_candidates;
        result.benchmark_work_records = resources.benchmark_work_records;
        result.benchmark_launches = resources.benchmark_launches;
    }
    return result;
}

}  // namespace

void validate_gpu_provider(const keysearcher_gpu_provider_v2& provider)
{
    if (provider.struct_size < sizeof(provider) ||
        provider.abi_version != KEYSEARCHER_GPU_PROVIDER_ABI_V2 ||
        provider.enumerate_device == nullptr || provider.create_device == nullptr ||
        provider.destroy_device == nullptr ||
        provider.configuration_fingerprint == nullptr ||
        provider.benchmark == nullptr || provider.search == nullptr ||
        provider.telemetry == nullptr) {
        throw std::runtime_error("GPU provider returned an incomplete ABI v2 table");
    }
    (void)bounded_string(provider.provider_name,
                         KEYSEARCHER_GPU_VERSION_CAPACITY, "provider name");
    (void)bounded_string(provider.provider_version,
                         KEYSEARCHER_GPU_VERSION_CAPACITY, "provider version");
}

ProviderDiscoveryResult discover_provider_devices(
    const keysearcher_gpu_provider_v2& provider)
{
    validate_gpu_provider(provider);
    ProviderDiscoveryResult discovery;
    for (std::uint32_t ordinal = 0U; ordinal < kMaximumProviderDevices; ++ordinal) {
        keysearcher_gpu_device_info_v1 device{};
        device.struct_size = sizeof(device);
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status = provider.enumerate_device(
            ordinal, &device, error.data(), error.size());
        if (status == KEYSEARCHER_GPU_STATUS_END) {
            break;
        }
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            discovery.warnings.push_back(
                provider_error(error, "enumerate GPU device " +
                                          std::to_string(ordinal), status));
            break;
        }
        discovery.devices.push_back(ProviderDeviceInfo{
            device.provider_device_index,
            bounded_string(device.stable_id, sizeof(device.stable_id),
                           "GPU stable ID"),
            bounded_string(device.display_name, sizeof(device.display_name),
                           "GPU display name"),
            device.compute_major,
            device.compute_minor,
        });
    }
    if (discovery.devices.size() == kMaximumProviderDevices) {
        discovery.warnings.push_back(
            "GPU provider reached the 256-device enumeration safety limit");
    }
    return discovery;
}

ProviderDiscoveryResult discover_provider_devices(
    const GpuProviderInstance& provider)
{
    return discover_provider_devices(provider.table);
}

std::vector<GpuPerformanceVariant> discover_gpu_performance_variants(
    const GpuProviderInstance& provider, unsigned device_index)
{
    if (!provider.performance) {
        return {};
    }
    std::vector<GpuPerformanceVariant> variants;
    unsigned production_count = 0U;
    for (std::uint32_t ordinal = 0U; ordinal < kMaximumPerformanceVariants;
         ++ordinal) {
        keysearcher_gpu_performance_variant_v1 variant{};
        variant.struct_size = sizeof(variant);
        std::array<char, kErrorCapacity> error{};
        const keysearcher_gpu_status status =
            provider.performance->enumerate_variant(
                device_index, ordinal, &variant, error.data(), error.size());
        if (status == KEYSEARCHER_GPU_STATUS_END) {
            break;
        }
        if (status != KEYSEARCHER_GPU_STATUS_OK) {
            throw std::runtime_error(provider_error(
                error, "enumerate GPU performance variant " +
                           std::to_string(ordinal),
                status));
        }
        constexpr std::uint32_t kKnownFlags =
            KEYSEARCHER_GPU_PERFORMANCE_VARIANT_PRODUCTION;
        if (variant.struct_size < sizeof(variant) ||
            (variant.flags & ~kKnownFlags) != 0U ||
            variant.work_group_size == 0U) {
            throw std::runtime_error(
                "GPU provider returned invalid performance-variant metadata");
        }
        const std::string id = bounded_string(
            variant.id, sizeof(variant.id), "performance variant ID");
        const std::string display_name = bounded_string(
            variant.display_name, sizeof(variant.display_name),
            "performance variant display name");
        bool duplicate = false;
        for (const GpuPerformanceVariant& existing : variants) {
            duplicate = duplicate || existing.id == id;
        }
        if (id.empty() || display_name.empty() || duplicate) {
            throw std::runtime_error(
                "GPU provider returned an empty or duplicate performance variant");
        }
        const bool production =
            (variant.flags &
             KEYSEARCHER_GPU_PERFORMANCE_VARIANT_PRODUCTION) != 0U;
        production_count += production ? 1U : 0U;
        GpuPerformanceVariant::Resources resources =
            describe_performance_variant(
                *provider.performance, device_index, id);
        if (resources.maximum_threads_per_work_group &&
            variant.work_group_size >
                *resources.maximum_threads_per_work_group) {
            throw std::runtime_error(
                "GPU performance variant exceeds its kernel thread limit");
        }
        variants.push_back(GpuPerformanceVariant{
            id,
            display_name,
            variant.work_group_size,
            production,
            std::move(resources),
        });
    }
    if (variants.size() == kMaximumPerformanceVariants) {
        throw std::runtime_error(
            "GPU provider reached the 32-variant enumeration safety limit");
    }
    if (variants.empty() || production_count != 1U) {
        throw std::runtime_error(
            "GPU provider must expose exactly one production performance variant");
    }
    return variants;
}

std::unique_ptr<GpuPerformanceBackend> make_provider_backend(
    const keysearcher_gpu_provider_v2& provider, unsigned device_index,
    unsigned duty_cycle_percent)
{
    validate_gpu_provider(provider);
    auto backend = std::make_unique<ProviderBackend>(
        provider, device_index, duty_cycle_percent);
    backend->set_identity();
    return backend;
}

std::unique_ptr<GpuPerformanceBackend> make_provider_backend(
    const GpuProviderInstance& provider, unsigned device_index,
    unsigned duty_cycle_percent)
{
    validate_gpu_provider(provider.table);
    auto backend = std::make_unique<ProviderBackend>(
        provider.table, device_index, duty_cycle_percent,
        provider.library_lifetime);
    backend->set_identity();
    return backend;
}

std::unique_ptr<GpuPerformanceBackend> make_provider_performance_backend(
    const GpuProviderInstance& provider, unsigned device_index,
    std::string_view variant_id)
{
    validate_gpu_provider(provider.table);
    if (!provider.performance || variant_id.empty()) {
        throw std::invalid_argument(
            "GPU provider has no selectable performance variant");
    }
    auto backend = std::make_unique<ProviderBackend>(
        provider.table, device_index, 100U, provider.library_lifetime,
        provider.performance->create_variant_device,
        std::string(variant_id), provider.performance->benchmark_variant);
    backend->set_identity();
    return backend;
}

}  // namespace keysearcher
