/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Native Metal execution engine for canonical fibre work. The engine embeds
 * an offline-compiled library, keeps immutable scheduling data resident, and
 * uses shared buffers for the first correctness-oriented implementation.
 * Every returned match is reconstructed and checked by the portable reference
 * before it crosses the provider boundary.
 */
#include "engine.hpp"

#include "embedded_library.hpp"
#include "../cpu_cmd05_constants.h"
#include "../gpu/fibre_schedule.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <tuple>

namespace keysearcher::metal_backend {
namespace {

constexpr std::size_t kWorkItemsPerRecord = 128U;
constexpr std::uint16_t kAdmissionBenchmarkSum = 100U;

struct ExecutionMetrics {
    std::uint64_t device_time_nanoseconds = 0U;
    std::uint32_t launch_count = 0U;
};

std::string text(NSString* value)
{
    if (value == nil) {
        return "unknown";
    }
    const char* utf8 = value.UTF8String;
    return utf8 == nullptr ? "unknown" : std::string(utf8);
}

std::uint32_t apple_family(id<MTLDevice> device)
{
#if defined(__MAC_14_0)
    if (@available(macOS 14.0, *)) {
        if ([device supportsFamily:MTLGPUFamilyApple9]) {
            return 9U;
        }
    }
#endif
    if ([device supportsFamily:MTLGPUFamilyApple8]) {
        return 8U;
    }
    if ([device supportsFamily:MTLGPUFamilyApple7]) {
        return 7U;
    }
    return 0U;
}

NSArray<id<MTLDevice>>* supported_devices()
{
    NSMutableArray<id<MTLDevice>>* supported = [NSMutableArray array];
    for (id<MTLDevice> device in MTLCopyAllDevices()) {
        if (apple_family(device) >= 7U) {
            [supported addObject:device];
        }
    }
    return supported;
}

std::string stable_id(id<MTLDevice> device)
{
    std::ostringstream output;
    output << "metal-" << std::hex << device.registryID;
    return output.str();
}

id<MTLBuffer> make_buffer(id<MTLDevice> device, NSUInteger length,
                          const char* operation)
{
    id<MTLBuffer> buffer = [device newBufferWithLength:length
                                               options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        throw std::runtime_error(std::string(operation) + ": allocation failed");
    }
    return buffer;
}

id<MTLBuffer> make_buffer_with_bytes(id<MTLDevice> device, const void* bytes,
                                     NSUInteger length, const char* operation)
{
    id<MTLBuffer> buffer = [device newBufferWithBytes:bytes
                                               length:length
                                              options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        throw std::runtime_error(std::string(operation) + ": allocation failed");
    }
    return buffer;
}

std::vector<cmd05::Key> validate_matches(
    const gpu::FibreMatch* matches, std::size_t count,
    std::uint64_t first_group, std::uint64_t end_group,
    const cmd05::Output& target)
{
    std::vector<std::tuple<std::uint64_t, std::uint32_t, cmd05::Key>> ordered;
    ordered.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const gpu::FibreMatch& match = matches[index];
        if (match.group < first_group || match.group >= end_group ||
            match.candidate >= cmd05::fibre_size(match.group)) {
            throw std::runtime_error("Metal returned a match outside the request");
        }
        const cmd05::Key expected =
            cmd05::key_for_ordinal(match.group, match.candidate);
        if (!std::equal(expected.begin(), expected.end(), match.key)) {
            throw std::runtime_error("Metal match disagrees with canonical fibre mapping");
        }
        if (!cmd05::verifies(expected, target)) {
            throw std::runtime_error("Metal returned a false-positive candidate");
        }
        ordered.emplace_back(match.group, match.candidate, expected);
    }
    std::sort(ordered.begin(), ordered.end(),
              [](const auto& left, const auto& right) {
                  return std::tie(std::get<0>(left), std::get<1>(left)) <
                         std::tie(std::get<0>(right), std::get<1>(right));
              });
    for (std::size_t index = 1; index < ordered.size(); ++index) {
        if (std::get<0>(ordered[index - 1U]) == std::get<0>(ordered[index]) &&
            std::get<1>(ordered[index - 1U]) == std::get<1>(ordered[index])) {
            throw std::runtime_error("Metal returned a duplicate candidate");
        }
    }
    std::vector<cmd05::Key> result;
    result.reserve(ordered.size());
    for (const auto& entry : ordered) {
        result.push_back(std::get<2>(entry));
    }
    return result;
}

}  // namespace

DiscoveryResult discover_devices()
{
    @autoreleasepool {
        DiscoveryResult result;
        NSArray<id<MTLDevice>>* devices = supported_devices();
        for (NSUInteger index = 0; index < devices.count; ++index) {
            id<MTLDevice> device = devices[index];
            result.devices.push_back(DeviceInfo{
                static_cast<std::uint32_t>(index), stable_id(device),
                text(device.name), apple_family(device)});
        }
        return result;
    }
}

class MetalEngine::Implementation {
public:
    Implementation(std::uint32_t provider_index,
                   const PerformanceVariant& variant)
        : variant_(variant),
          domain_(gpu::build_fibre_domain(gpu::full_byte_positions()))
    {
        @autoreleasepool {
            NSArray<id<MTLDevice>>* devices = supported_devices();
            if (provider_index >= devices.count) {
                throw std::out_of_range("Metal provider device index is invalid");
            }
            if (!is_valid_storage_policy(variant_)) {
                throw std::invalid_argument(
                    "Metal performance variant has an unsupported storage "
                    "policy");
            }
            device_ = devices[provider_index];
            family_ = apple_family(device_);
            command_queue_ = [device_ newCommandQueue];
            if (command_queue_ == nil) {
                throw std::runtime_error("create Metal command queue failed");
            }

            dispatch_data_t library_data = dispatch_data_create(
                kEmbeddedMetalLibrary, kEmbeddedMetalLibrarySize,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{});
            NSError* error = nil;
            library_ = [device_ newLibraryWithData:library_data error:&error];
            if (library_ == nil) {
                throw std::runtime_error("load embedded Metal library: " +
                                         text(error.localizedDescription));
            }
            id<MTLFunction> prepare_function =
                [library_ newFunctionWithName:@"keysearcher_metal_prepare"];
            if (prepare_function == nil) {
                throw std::runtime_error("find Metal prepare kernel failed");
            }
            prepare_pipeline_ = [device_
                newComputePipelineStateWithFunction:prepare_function
                                              error:&error];
            if (prepare_pipeline_ == nil) {
                throw std::runtime_error(
                    "create Metal prepare compute pipeline: " +
                    text(error.localizedDescription));
            }

            NSString* function_name = nil;
            switch (variant_.threadgroup_storage) {
            case ThreadgroupStorage::keys_row_major_wg128:
                function_name = family_ >= 8U
                    ? @"keysearcher_metal_search_apple8_threadgroup_keys"
                    : @"keysearcher_metal_search_apple7_threadgroup_keys";
                break;
            case ThreadgroupStorage::keys_plane_major_wg64:
                function_name = family_ >= 8U
                    ? @"keysearcher_metal_search_apple8_tg_keys_plane_wg64"
                    : @"keysearcher_metal_search_apple7_tg_keys_plane_wg64";
                break;
            case ThreadgroupStorage::keys_and_data_plane_wg64:
                function_name = family_ >= 8U
                    ? @"keysearcher_metal_search_apple8_tg_keys_data_wg64"
                    : @"keysearcher_metal_search_apple7_tg_keys_data_wg64";
                break;
            case ThreadgroupStorage::keys_and_data_plane_wg32:
                function_name = family_ >= 8U
                    ? @"keysearcher_metal_search_apple8_tg_keys_data_wg32"
                    : @"keysearcher_metal_search_apple7_tg_keys_data_wg32";
                break;
            case ThreadgroupStorage::none:
                if (variant_.round_state_storage ==
                    RoundStateStorage::compact) {
                    function_name = family_ >= 8U
                        ? @"keysearcher_metal_search_apple8_compact_state"
                        : @"keysearcher_metal_search_apple7_compact_state";
                } else {
                    function_name = family_ >= 8U
                        ? @"keysearcher_metal_search_apple8"
                        : @"keysearcher_metal_search_apple7";
                }
                break;
            }
            id<MTLFunction> function = [library_ newFunctionWithName:function_name];
            if (function == nil) {
                throw std::runtime_error("find Metal search kernel failed");
            }
            if (variant_.pipeline_maximum_threads) {
                MTLComputePipelineDescriptor* descriptor =
                    [[MTLComputePipelineDescriptor alloc] init];
                descriptor.computeFunction = function;
                descriptor.maxTotalThreadsPerThreadgroup =
                    *variant_.pipeline_maximum_threads;
                descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
                pipeline_ = [device_
                    newComputePipelineStateWithDescriptor:descriptor
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:&error];
            } else {
                pipeline_ = [device_
                    newComputePipelineStateWithFunction:function error:&error];
            }
            if (pipeline_ == nil) {
                throw std::runtime_error("create Metal compute pipeline: " +
                                         text(error.localizedDescription));
            }
            if (pipeline_.maxTotalThreadsPerThreadgroup <
                    variant_.thread_group_size ||
                variant_.thread_group_size % pipeline_.threadExecutionWidth != 0U) {
                throw std::runtime_error(
                    "Metal performance variant has an unsupported thread-group size");
            }
            const std::size_t dynamic_tg_bytes =
                dynamic_threadgroup_memory_bytes(variant_.threadgroup_storage);
            if (dynamic_tg_bytes > 0U &&
                pipeline_.staticThreadgroupMemoryLength + dynamic_tg_bytes >
                    device_.maxThreadgroupMemoryLength) {
                throw std::runtime_error(
                    "Metal device has insufficient threadgroup memory for "
                    "the selected storage variant");
            }

            pair_choices_ = make_buffer_with_bytes(
                device_, domain_.pair_choices.data(),
                domain_.pair_choices.size() * sizeof(std::uint16_t),
                "allocate Metal pair choices");
            round_rotations_ = make_buffer_with_bytes(
                device_, cmd05_round_key, sizeof(cmd05_round_key),
                "allocate Metal round rotations");
            round_modes_ = make_buffer_with_bytes(
                device_, cmd05_round_mode, sizeof(cmd05_round_mode),
                "allocate Metal round modes");
            work_ = make_buffer(device_,
                                variant_.work_capacity * sizeof(gpu::FibreWork),
                                "allocate Metal work records");
            target_ = make_buffer(device_, sizeof(cmd05::Output),
                                  "allocate Metal target");
            match_count_ = make_buffer(device_, sizeof(std::uint32_t),
                                       "allocate Metal match count");
            matches_ = make_buffer(
                device_, static_cast<NSUInteger>(gpu::kFibreMatchCapacity) *
                             sizeof(gpu::FibreMatch),
                "allocate Metal matches");
            if (variant_.production) {
                fingerprint_ = "metal-bitslice-v3.apple" +
                    std::to_string(family_) + ".private128.batch512";
            } else {
                fingerprint_ = "metal-bitslice-v3.apple" +
                    std::to_string(family_) + ".exp." +
                    std::string(variant_.id);
            }
        }
    }

    std::string_view fingerprint() const noexcept { return fingerprint_; }

    std::uint64_t benchmark()
    {
        const std::uint64_t first = gpu::canonical_group_number(
            kAdmissionBenchmarkSum, kAdmissionBenchmarkSum,
            kAdmissionBenchmarkSum, 0U);
        cmd05::Output target{};
        target.fill(0xFFU);
        const auto started = std::chrono::steady_clock::now();
        const SearchResult result = search(
            first, first + 1U, target, {}, {}, {});
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count();
        if (elapsed <= 0) {
            throw std::runtime_error("Metal benchmark clock did not advance");
        }
        const std::uint64_t rate =
            result.candidates_tested * UINT64_C(1000000000) /
            static_cast<std::uint64_t>(elapsed);
        return rate == 0U ? 1U : rate;
    }

    PerformanceSample capture_performance_sample()
    {
        const std::uint64_t first = gpu::canonical_group_number(
            kPerformanceBenchmarkSum, kPerformanceBenchmarkSum,
            kPerformanceBenchmarkSum, 0U);
        cmd05::Output target{};
        target.fill(0xFFU);
        ExecutionMetrics metrics;
        const auto started = std::chrono::steady_clock::now();
        const SearchResult result = search(
            first, first + kPerformanceBenchmarkGroupCount, target, {}, {}, {},
            &metrics);
        const std::uint64_t elapsed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - started).count());
        if (elapsed == 0U || metrics.device_time_nanoseconds == 0U) {
            throw std::runtime_error("Metal benchmark clock did not advance");
        }
        const std::uint32_t expected_launches = static_cast<std::uint32_t>(
            (kPerformanceBenchmarkWorkRecords + variant_.work_capacity - 1U) /
            variant_.work_capacity);
        if (result.candidates_tested != kPerformanceBenchmarkCandidates ||
            metrics.launch_count != expected_launches) {
            throw std::runtime_error(
                "Metal benchmark workload disagrees with its declared shape");
        }
        return PerformanceSample{
            result.candidates_tested, elapsed, metrics.device_time_nanoseconds,
            metrics.launch_count};
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback& batch_callback,
                        ExecutionMetrics* metrics = nullptr)
    {
        if (end_group < first_group || end_group > cmd05::kCanonicalGroupCount) {
            throw std::out_of_range("Metal search fibre interval is invalid");
        }
        gpu::FibreWorkSource source(domain_, first_group, end_group - first_group);
        std::vector<gpu::FibreWork> work;
        work.reserve(variant_.work_capacity);
        std::uint64_t candidates_tested = 0U;
        std::uint64_t candidates_found = 0U;
        std::uint64_t reported_groups = 0U;

        std::memcpy(target_.contents, target.data(), target.size());
        while (true) {
            work.clear();
            std::uint64_t batch_candidates = 0U;
            while (work.size() < variant_.work_capacity) {
                gpu::FibreWork record{};
                if (!source.next(&record, std::numeric_limits<std::uint32_t>::max())) {
                    break;
                }
                batch_candidates += record.candidate_count;
                work.push_back(record);
            }
            if (work.empty()) {
                break;
            }
            const std::uint64_t device_time =
                execute_batch(work, metrics != nullptr);
            if (metrics != nullptr) {
                metrics->device_time_nanoseconds += device_time;
                ++metrics->launch_count;
            }
            const std::uint32_t match_count =
                *static_cast<const std::uint32_t*>(match_count_.contents);
            if (match_count > gpu::kFibreMatchCapacity) {
                throw std::runtime_error(
                    "Metal match buffer exhausted; batch result is incomplete");
            }
            const auto* raw = static_cast<const gpu::FibreMatch*>(matches_.contents);
            const std::vector<cmd05::Key> validated = validate_matches(
                raw, match_count, first_group, end_group, target);
            for (const cmd05::Key& key : validated) {
                if (candidate_callback && !candidate_callback(key)) {
                    throw CallbackFailure("candidate");
                }
            }
            candidates_found += validated.size();
            candidates_tested += batch_candidates;
            const std::uint64_t completed_groups = source.completed_groups();
            if (completed_groups != reported_groups) {
                if (progress_callback && !progress_callback(completed_groups)) {
                    throw CallbackFailure("progress");
                }
                reported_groups = completed_groups;
            }
            if (batch_callback && !batch_callback()) {
                throw CallbackFailure("batch completion");
            }
        }
        if (candidates_tested != cmd05::candidate_count(first_group, end_group)) {
            throw std::runtime_error(
                "Metal candidate count disagrees with canonical arithmetic");
        }
        return SearchResult{candidates_tested, candidates_found};
    }

private:
    std::uint64_t execute_batch(const std::vector<gpu::FibreWork>& work,
                                bool capture_device_time)
    {
        @autoreleasepool {
            std::memcpy(work_.contents, work.data(),
                        work.size() * sizeof(gpu::FibreWork));
            *static_cast<std::uint32_t*>(match_count_.contents) = 0U;
            id<MTLCommandBuffer> command = [command_queue_ commandBuffer];
            if (command == nil) {
                throw std::runtime_error("create Metal command buffer failed");
            }
            const std::uint32_t record_count =
                static_cast<std::uint32_t>(work.size());

            /* Prepare shared round-23 outputs in parallel on the GPU before
             * the bitsliced search pass. Ending this encoder guarantees all
             * work-buffer writes are visible to the following search encoder
             * in the same command buffer without an extra host wait. */
            id<MTLComputeCommandEncoder> prepare_encoder =
                [command computeCommandEncoder];
            if (prepare_encoder == nil) {
                throw std::runtime_error(
                    "create Metal prepare command encoding failed");
            }
            [prepare_encoder setComputePipelineState:prepare_pipeline_];
            [prepare_encoder setBuffer:work_ offset:0 atIndex:0];
            [prepare_encoder setBuffer:pair_choices_ offset:0 atIndex:1];
            [prepare_encoder setBytes:&record_count
                               length:sizeof(record_count)
                              atIndex:2];
            const NSUInteger prepare_group = std::min<NSUInteger>(
                work.size(),
                std::min<NSUInteger>(
                    64U, prepare_pipeline_.maxTotalThreadsPerThreadgroup));
            [prepare_encoder dispatchThreads:MTLSizeMake(work.size(), 1U, 1U)
                       threadsPerThreadgroup:MTLSizeMake(prepare_group, 1U, 1U)];
            [prepare_encoder endEncoding];

            id<MTLComputeCommandEncoder> encoder =
                [command computeCommandEncoder];
            if (encoder == nil) {
                throw std::runtime_error("create Metal command encoding failed");
            }
            [encoder setComputePipelineState:pipeline_];
            [encoder setBuffer:work_ offset:0 atIndex:0];
            [encoder setBuffer:pair_choices_ offset:0 atIndex:1];
            [encoder setBuffer:round_rotations_ offset:0 atIndex:2];
            [encoder setBuffer:round_modes_ offset:0 atIndex:3];
            [encoder setBuffer:target_ offset:0 atIndex:4];
            [encoder setBuffer:match_count_ offset:0 atIndex:5];
            [encoder setBuffer:matches_ offset:0 atIndex:6];
            [encoder setBytes:&record_count length:sizeof(record_count) atIndex:7];
            const std::size_t dynamic_tg_bytes =
                dynamic_threadgroup_memory_bytes(variant_.threadgroup_storage);
            if (dynamic_tg_bytes > 0U) {
                [encoder setThreadgroupMemoryLength:dynamic_tg_bytes
                                            atIndex:0];
            }
            [encoder dispatchThreads:MTLSizeMake(
                                         work.size() * kWorkItemsPerRecord,
                                         1U, 1U)
                    threadsPerThreadgroup:MTLSizeMake(
                                              variant_.thread_group_size,
                                              1U, 1U)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("execute Metal fibre kernel: " +
                                         text(command.error.localizedDescription));
            }
            if (!capture_device_time) {
                return 0U;
            }
            const NSTimeInterval device_seconds =
                command.GPUEndTime - command.GPUStartTime;
            if (device_seconds <= 0.0) {
                throw std::runtime_error(
                    "execute Metal fibre kernel: GPU clock did not advance");
            }
            return static_cast<std::uint64_t>(
                device_seconds * 1000000000.0);
        }
    }

    PerformanceVariant variant_;
    id<MTLDevice> device_;
    id<MTLCommandQueue> command_queue_;
    id<MTLLibrary> library_;
    id<MTLComputePipelineState> prepare_pipeline_;
    id<MTLComputePipelineState> pipeline_;
    id<MTLBuffer> pair_choices_;
    id<MTLBuffer> round_rotations_;
    id<MTLBuffer> round_modes_;
    id<MTLBuffer> work_;
    id<MTLBuffer> target_;
    id<MTLBuffer> match_count_;
    id<MTLBuffer> matches_;
    std::uint32_t family_ = 0U;
    gpu::FibreDomain domain_;
    std::string fingerprint_;
};

MetalEngine::MetalEngine(std::uint32_t provider_index)
    : MetalEngine(provider_index, kProductionVariant) {}

MetalEngine::MetalEngine(std::uint32_t provider_index,
                         const PerformanceVariant& variant)
    : implementation_(
          std::make_unique<Implementation>(provider_index, variant)) {}

MetalEngine::~MetalEngine() = default;

std::string_view MetalEngine::configuration_fingerprint() const noexcept
{
    return implementation_->fingerprint();
}

std::uint64_t MetalEngine::benchmark()
{
    return implementation_->benchmark();
}

PerformanceSample MetalEngine::capture_performance_sample()
{
    return implementation_->capture_performance_sample();
}

SearchResult MetalEngine::search(
    std::uint64_t first_group, std::uint64_t end_group,
    const cmd05::Output& target, const CandidateCallback& candidate_callback,
    const ProgressCallback& progress_callback,
    const BatchCallback& batch_callback)
{
    return implementation_->search(first_group, end_group, target,
                                   candidate_callback, progress_callback,
                                   batch_callback);
}

}  // namespace keysearcher::metal_backend
