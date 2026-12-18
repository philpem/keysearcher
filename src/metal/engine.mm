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

/* The M1 Max sweep peaked at 512 records per command buffer. This remains a
 * host batching choice rather than part of the shared fibre scheduler. */
constexpr std::size_t kWorkCapacity = 512U;
constexpr std::size_t kWorkItemsPerRecord = 128U;
constexpr NSUInteger kThreadGroupSize = 128U;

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
    explicit Implementation(std::uint32_t provider_index)
        : domain_(gpu::build_fibre_domain(gpu::full_byte_positions()))
    {
        @autoreleasepool {
            NSArray<id<MTLDevice>>* devices = supported_devices();
            if (provider_index >= devices.count) {
                throw std::out_of_range("Metal provider device index is invalid");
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
            NSString* function_name = family_ >= 8U
                ? @"keysearcher_metal_search_apple8"
                : @"keysearcher_metal_search_apple7";
            id<MTLFunction> function = [library_ newFunctionWithName:function_name];
            if (function == nil) {
                throw std::runtime_error("find Metal search kernel failed");
            }
            pipeline_ = [device_ newComputePipelineStateWithFunction:function
                                                               error:&error];
            if (pipeline_ == nil) {
                throw std::runtime_error("create Metal compute pipeline: " +
                                         text(error.localizedDescription));
            }
            if (pipeline_.maxTotalThreadsPerThreadgroup < kThreadGroupSize) {
                throw std::runtime_error("Metal device cannot run 128-thread groups");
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
            work_ = make_buffer(device_, kWorkCapacity * sizeof(gpu::FibreWork),
                                "allocate Metal work records");
            target_ = make_buffer(device_, sizeof(cmd05::Output),
                                  "allocate Metal target");
            match_count_ = make_buffer(device_, sizeof(std::uint32_t),
                                       "allocate Metal match count");
            matches_ = make_buffer(
                device_, static_cast<NSUInteger>(gpu::kFibreMatchCapacity) *
                             sizeof(gpu::FibreMatch),
                "allocate Metal matches");
            fingerprint_ = "metal-bitslice-v2.apple" +
                std::to_string(family_) + ".private128.batch512.ternary59";
        }
    }

    std::string_view fingerprint() const noexcept { return fingerprint_; }

    std::uint64_t benchmark()
    {
        constexpr std::uint16_t kBenchmarkSum = 100U;
        const std::uint64_t first = gpu::canonical_group_number(
            kBenchmarkSum, kBenchmarkSum, kBenchmarkSum, 0U);
        cmd05::Output target{};
        target.fill(0xFFU);
        const auto started = std::chrono::steady_clock::now();
        const SearchResult result = search(first, first + 1U, target, {}, {}, {});
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count();
        if (elapsed <= 0) {
            throw std::runtime_error("Metal benchmark clock did not advance");
        }
        const std::uint64_t rate = result.candidates_tested * UINT64_C(1000000000) /
            static_cast<std::uint64_t>(elapsed);
        return rate == 0U ? 1U : rate;
    }

    SearchResult search(std::uint64_t first_group, std::uint64_t end_group,
                        const cmd05::Output& target,
                        const CandidateCallback& candidate_callback,
                        const ProgressCallback& progress_callback,
                        const BatchCallback& batch_callback)
    {
        if (end_group < first_group || end_group > cmd05::kCanonicalGroupCount) {
            throw std::out_of_range("Metal search fibre interval is invalid");
        }
        gpu::FibreWorkSource source(domain_, first_group, end_group - first_group);
        std::vector<gpu::FibreWork> work;
        work.reserve(kWorkCapacity);
        std::uint64_t candidates_tested = 0U;
        std::uint64_t candidates_found = 0U;
        std::uint64_t reported_groups = 0U;

        std::memcpy(target_.contents, target.data(), target.size());
        while (true) {
            work.clear();
            std::uint64_t batch_candidates = 0U;
            while (work.size() < kWorkCapacity) {
                gpu::FibreWork record{};
                if (!source.next(&record, std::numeric_limits<std::uint32_t>::max())) {
                    break;
                }
                record.first_round_output = cmd05::first_round_output(
                    gpu::key_for_work_candidate(domain_, record, 0U));
                batch_candidates += record.candidate_count;
                work.push_back(record);
            }
            if (work.empty()) {
                break;
            }
            execute_batch(work);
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
    void execute_batch(const std::vector<gpu::FibreWork>& work)
    {
        @autoreleasepool {
            std::memcpy(work_.contents, work.data(),
                        work.size() * sizeof(gpu::FibreWork));
            *static_cast<std::uint32_t*>(match_count_.contents) = 0U;
            id<MTLCommandBuffer> command = [command_queue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            if (command == nil || encoder == nil) {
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
            const std::uint32_t record_count = static_cast<std::uint32_t>(work.size());
            [encoder setBytes:&record_count length:sizeof(record_count) atIndex:7];
            [encoder dispatchThreads:MTLSizeMake(work.size() * kWorkItemsPerRecord, 1U, 1U)
                    threadsPerThreadgroup:MTLSizeMake(kThreadGroupSize, 1U, 1U)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error("execute Metal fibre kernel: " +
                                         text(command.error.localizedDescription));
            }
        }
    }

    id<MTLDevice> device_;
    id<MTLCommandQueue> command_queue_;
    id<MTLLibrary> library_;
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
    : implementation_(std::make_unique<Implementation>(provider_index)) {}

MetalEngine::~MetalEngine() = default;

std::string_view MetalEngine::configuration_fingerprint() const noexcept
{
    return implementation_->fingerprint();
}

std::uint64_t MetalEngine::benchmark()
{
    return implementation_->benchmark();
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
