/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Worker executor configuration independent of network and compute code. CLI
 * backend selections are resolved into stable executor instances and CPU
 * admission policy so discovery can produce multiple devices without teaching
 * orchestration about provider-specific naming or configuration.
 */
#ifndef KEYSEARCHER_EXECUTOR_CONFIG_HPP
#define KEYSEARCHER_EXECUTOR_CONFIG_HPP

#include "gpu_device.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher {

inline constexpr unsigned kMaximumCpuThreads = 256U;
inline constexpr std::uint64_t kDefaultMinimumCpuRate = 50000U;
inline constexpr unsigned kMinimumGpuDutyCyclePercent = 5U;
inline constexpr unsigned kMaximumGpuDutyCyclePercent = 100U;

/* Local execution mechanism. GPU vendor kinds are provider metadata and must
 * never be derived from this classification. */
enum class BackendKind {
    cpu,
    gpu,
    fpga,
};

enum class CpuAdmissionDecision {
    admit,
    skip,
    reject,
};

std::string_view backend_kind_name(BackendKind kind);

struct ConfiguredFpga {
    // Operator-controlled stable name used in the executor state filename.
    std::string name;
    std::string transport;
    std::string endpoint;
    // Limits concurrently active tiles without changing physical frame
    // geometry. An unset value uses every tile reported by the image.
    std::optional<std::size_t> maximum_active_tiles;
};

struct ExecutorSpec {
    // Stable local name used in state filenames and operator diagnostics.
    std::string instance_name;
    BackendKind backend_kind;
    // CPU-only settings are zero/false for non-CPU executor instances.
    unsigned cpu_threads;
    bool cpu_idle_priority;
    // Automatic CPU discovery may omit a host below this measured rate. An
    // explicitly required CPU turns the same condition into a startup error.
    std::uint64_t minimum_rate;
    bool required;
    // Present only for a GPU selected from the provider registry.
    std::optional<GpuDeviceReference> gpu_device;
    // Present only for explicitly configured FPGA executor instances.
    std::optional<ConfiguredFpga> fpga;
    // GPU launch pacing policy. Non-GPU executors retain the default but do
    // not interpret it.
    unsigned gpu_duty_cycle_percent = kMaximumGpuDutyCyclePercent;
};

struct ExecutorSelection {
    /* require_cpu records an explicit CPU request, keeping it alongside an
     * initialized accelerator as well as making admission failure fatal. */
    bool enable_cpu = true;
    bool enable_gpus = true;
    bool enable_fpgas = true;
    bool require_cpu = false;
    bool require_gpu = false;
    std::uint64_t minimum_cpu_rate = kDefaultMinimumCpuRate;
    // Empty selects every registered provider. Legacy --backend cuda sets
    // this to {"cuda"} without changing provider-derived backend identity.
    std::vector<std::string> gpu_provider_names;
    std::vector<std::string> gpu_ids;
    unsigned gpu_duty_cycle_percent = kMaximumGpuDutyCyclePercent;
    std::vector<ConfiguredFpga> fpgas;
};

std::vector<BackendKind> parse_backend_selection(std::string_view value);
ConfiguredFpga parse_fpga_configuration(std::string_view value);
CpuAdmissionDecision evaluate_cpu_admission(
    std::uint64_t measured_rate, std::uint64_t minimum_rate, bool required);

/* Choose a background-search concurrency from process-visible topology.
 * Physical cores avoid oversubscribing simultaneous multithreading siblings;
 * one core is reserved for the operating system and interactive work. */
unsigned recommended_cpu_threads(unsigned logical_processors,
                                 unsigned physical_cores);

std::vector<ExecutorSpec> resolve_executor_specs(
    const ExecutorSelection& selection,
    const std::vector<DiscoveredGpu>& discovered_gpus, unsigned cpu_threads,
    bool cpu_idle_priority);

/* Apply the campaign's power policy after accelerator backends have been
 * initialized. An optional CPU is the fallback when no accelerator initialized;
 * an explicitly required CPU remains selected alongside accelerators.
 * Accelerator candidates remain selected after an initialization failure so
 * the normal executor recovery policy can retry them. */
std::vector<ExecutorSpec> apply_accelerator_cpu_policy(
    const std::vector<ExecutorSpec>& candidates,
    const std::vector<std::string>& initialized_accelerator_names);

}  // namespace keysearcher

#endif
