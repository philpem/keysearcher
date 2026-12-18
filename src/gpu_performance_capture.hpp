/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Public entry point for provider-neutral offline GPU performance capture.
 */
#ifndef KEYSEARCHER_GPU_PERFORMANCE_CAPTURE_HPP
#define KEYSEARCHER_GPU_PERFORMANCE_CAPTURE_HPP

#include "executor_config.hpp"
#include "gpu_provider_registry.hpp"
#include "operator_log.hpp"

#include <filesystem>
#include <vector>

namespace keysearcher::worker {

/* Qualify and repeatedly benchmark selected GPU devices without contacting a
 * campaign server. The flushed line-oriented log preserves partial evidence
 * if a later sample or device fails. */
bool capture_gpu_performance(
    OperatorLog& log, const std::filesystem::path& output_path,
    const std::vector<ExecutorSpec>& executors,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers);

/* Run a short, non-qualifying capture for optimization iteration. It retains
 * the v2 balanced sample order and evidence fields but deliberately skips all
 * correctness vectors; its output must not be used as qualification evidence. */
bool capture_gpu_benchmark(
    OperatorLog& log, const std::filesystem::path& output_path,
    const std::vector<ExecutorSpec>& executors,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers);

}  // namespace keysearcher::worker

#endif
