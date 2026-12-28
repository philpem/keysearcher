/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Resolve the current command-line backend selection into explicit executor
 * instances. Instance naming is authoritative here because it determines which
 * durable state database is reopened after a restart.
 */
#include "executor_config.hpp"

#include <keysearcher/fpga_backend.hpp>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <stdexcept>
#include <system_error>

namespace keysearcher {
namespace {

void validate_filename_component(std::string_view value,
                                 std::string_view description)
{
    if (value.empty()) {
        throw std::invalid_argument(std::string(description) + " must not be empty");
    }
    for (const char value_character : value) {
        const unsigned char character =
            static_cast<unsigned char>(value_character);
        if (std::islower(character) == 0 && std::isdigit(character) == 0 &&
            character != '-') {
            throw std::invalid_argument(std::string(description) +
                                        " must contain lowercase letters, digits "
                                        "or hyphens");
        }
    }
}

void validate_fpga_configuration(const ConfiguredFpga& fpga)
{
    validate_filename_component(fpga.name, "FPGA name");
    if (fpga.transport != "uart") {
        throw std::invalid_argument("only the FPGA uart transport is supported");
    }
    if (fpga.endpoint.empty() || fpga.endpoint.front() != '/') {
        throw std::invalid_argument("FPGA UART endpoint must be an absolute path");
    }
    if (fpga.maximum_active_tiles &&
        (*fpga.maximum_active_tiles == 0U ||
         *fpga.maximum_active_tiles > kMaximumFpgaTileCount)) {
        throw std::invalid_argument(
            "FPGA max-tiles must be between one and eight");
    }
}

// Parse the only supported per-device policy suffix. Rejecting unknown fields
// keeps a mistyped power limit from silently enabling every physical tile.
std::size_t parse_fpga_maximum_active_tiles(std::string_view setting)
{
    constexpr std::string_view prefix = "max-tiles=";
    if (setting.substr(0U, prefix.size()) != prefix ||
        setting.find(',', prefix.size()) != std::string_view::npos) {
        throw std::invalid_argument(
            "--fpga accepts only the optional max-tiles=N setting");
    }

    const std::string_view value_text = setting.substr(prefix.size());
    std::size_t value = 0U;
    const std::from_chars_result parsed = std::from_chars(
        value_text.data(), value_text.data() + value_text.size(), value);
    if (value_text.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != value_text.data() + value_text.size() || value == 0U ||
        value > kMaximumFpgaTileCount) {
        throw std::invalid_argument(
            "FPGA max-tiles must be between one and eight");
    }
    return value;
}

}  // namespace

std::string_view backend_kind_name(BackendKind kind)
{
    switch (kind) {
    case BackendKind::cpu:
        return "cpu";
    case BackendKind::gpu:
        return "gpu";
    case BackendKind::fpga:
        return "fpga";
    }
    throw std::invalid_argument("executor backend kind is invalid");
}

std::vector<BackendKind> parse_backend_selection(std::string_view value)
{
    std::vector<BackendKind> selected;
    std::size_t first = 0;
    while (first <= value.size()) {
        const std::size_t comma = value.find(',', first);
        const std::size_t end = comma == std::string_view::npos ? value.size() : comma;
        const std::string_view name = value.substr(first, end - first);
        BackendKind kind;
        if (name == "cpu") {
            kind = BackendKind::cpu;
        } else if (name == "cuda") {
            /* Preserve the legacy spelling while provider metadata remains
             * authoritative for the server-visible cuda backend kind. */
            kind = BackendKind::gpu;
        } else if (name == "fpga") {
            kind = BackendKind::fpga;
        } else {
            throw std::invalid_argument("backend list accepts cpu, cuda and fpga");
        }
        if (std::find(selected.begin(), selected.end(), kind) != selected.end()) {
            throw std::invalid_argument("backend list contains a duplicate: " +
                                        std::string(name));
        }
        selected.push_back(kind);
        if (comma == std::string_view::npos) {
            break;
        }
        first = comma + 1U;
    }
    return selected;
}

ConfiguredFpga parse_fpga_configuration(std::string_view value)
{
    const std::size_t equals = value.find('=');
    const std::size_t colon = value.find(':', equals == std::string_view::npos
                                                 ? 0U
                                                 : equals + 1U);
    const std::size_t comma = value.find(
        ',', colon == std::string_view::npos ? 0U : colon + 1U);
    const std::size_t endpoint_end =
        comma == std::string_view::npos ? value.size() : comma;
    if (equals == std::string_view::npos || equals == 0U ||
        colon == std::string_view::npos || colon == equals + 1U ||
        colon + 1U == endpoint_end) {
        throw std::invalid_argument(
            "--fpga requires NAME=uart:/absolute/device/path[,max-tiles=N]");
    }
    std::optional<std::size_t> maximum_active_tiles;
    if (comma != std::string_view::npos) {
        maximum_active_tiles =
            parse_fpga_maximum_active_tiles(value.substr(comma + 1U));
    }
    ConfiguredFpga fpga{
        std::string(value.substr(0U, equals)),
        std::string(value.substr(equals + 1U, colon - equals - 1U)),
        std::string(value.substr(colon + 1U, endpoint_end - colon - 1U)),
        maximum_active_tiles,
    };
    validate_fpga_configuration(fpga);
    return fpga;
}

CpuAdmissionDecision evaluate_cpu_admission(
    std::uint64_t measured_rate, std::uint64_t minimum_rate, bool required)
{
    if (measured_rate >= minimum_rate) {
        return CpuAdmissionDecision::admit;
    }
    return required ? CpuAdmissionDecision::reject : CpuAdmissionDecision::skip;
}

unsigned recommended_cpu_threads(unsigned logical_processors,
                                 unsigned physical_cores)
{
    const unsigned usable_logical = std::max(1U, logical_processors);
    const unsigned topology_limit = physical_cores == 0U
        ? usable_logical
        : std::min(physical_cores, usable_logical);
    const unsigned reserved = topology_limit > 1U ? 1U : 0U;
    return std::min(kMaximumCpuThreads, topology_limit - reserved);
}

namespace {

bool selected_gpu(const ExecutorSelection& selection,
                  const DiscoveredGpu& device)
{
    const bool selected_provider =
        selection.gpu_provider_names.empty() ||
        std::find(selection.gpu_provider_names.begin(),
                  selection.gpu_provider_names.end(),
                  device.reference.provider_name) !=
            selection.gpu_provider_names.end();
    const bool selected_device =
        selection.gpu_ids.empty() ||
        std::find(selection.gpu_ids.begin(), selection.gpu_ids.end(),
                  device.stable_id) != selection.gpu_ids.end();
    return selected_provider && selected_device;
}

void validate_stable_id(std::string_view stable_id)
{
    validate_filename_component(stable_id, "discovered GPU stable ID");
}

bool contains_accelerator(
    const std::vector<ExecutorSpec>& candidates, std::string_view name)
{
    for (const ExecutorSpec& candidate : candidates) {
        if (candidate.backend_kind != BackendKind::cpu &&
            candidate.instance_name == name) {
            return true;
        }
    }
    return false;
}

}  // namespace

std::vector<ExecutorSpec> resolve_executor_specs(
    const ExecutorSelection& selection,
    const std::vector<DiscoveredGpu>& discovered_gpus, unsigned cpu_threads,
    bool cpu_idle_priority)
{
    if (cpu_threads == 0U || cpu_threads > kMaximumCpuThreads) {
        throw std::invalid_argument(
            "CPU executor thread count must be between 1 and 256");
    }
    if (selection.gpu_duty_cycle_percent < kMinimumGpuDutyCyclePercent ||
        selection.gpu_duty_cycle_percent > kMaximumGpuDutyCyclePercent) {
        throw std::invalid_argument(
            "GPU duty cycle must be between 5 and 100 percent");
    }
    for (std::size_t index = 0; index < selection.gpu_ids.size(); ++index) {
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (selection.gpu_ids[previous] == selection.gpu_ids[index]) {
                throw std::invalid_argument(
                    "GPU selection contains a duplicate: " +
                    selection.gpu_ids[index]);
            }
        }
    }
    std::vector<ExecutorSpec> executors;
    if (selection.enable_cpu) {
        executors.push_back(ExecutorSpec{
            "cpu", BackendKind::cpu, cpu_threads, cpu_idle_priority,
            selection.minimum_cpu_rate, selection.require_cpu,
            std::nullopt, std::nullopt});
    }

    std::vector<std::string> matched_ids;
    if (selection.enable_gpus) {
        for (const DiscoveredGpu& device : discovered_gpus) {
            validate_stable_id(device.stable_id);
            if (!selected_gpu(selection, device)) {
                continue;
            }
            if (std::find(matched_ids.begin(), matched_ids.end(), device.stable_id) !=
                matched_ids.end()) {
                throw std::invalid_argument("duplicate discovered GPU stable ID: " +
                                            device.stable_id);
            }
            matched_ids.push_back(device.stable_id);
            executors.push_back(ExecutorSpec{
                "gpu-" + device.stable_id,
                BackendKind::gpu,
                0U,
                false,
                0U,
                false,
                device.reference,
                std::nullopt,
                selection.gpu_duty_cycle_percent,
            });
        }
    }
    for (const std::string& requested_id : selection.gpu_ids) {
        if (std::find(matched_ids.begin(), matched_ids.end(), requested_id) ==
            matched_ids.end()) {
            throw std::invalid_argument("selected GPU was not discovered: " +
                                        requested_id);
        }
    }
    if (selection.require_gpu && matched_ids.empty()) {
        throw std::invalid_argument("no selected GPU is available");
    }

    if (selection.enable_fpgas) {
        std::vector<std::string> fpga_names;
        std::vector<std::string> fpga_endpoints;
        for (const ConfiguredFpga& fpga : selection.fpgas) {
            validate_fpga_configuration(fpga);
            if (std::find(fpga_names.begin(), fpga_names.end(), fpga.name) !=
                fpga_names.end()) {
                throw std::invalid_argument("duplicate configured FPGA name: " +
                                            fpga.name);
            }
            if (std::find(fpga_endpoints.begin(), fpga_endpoints.end(),
                          fpga.endpoint) != fpga_endpoints.end()) {
                throw std::invalid_argument(
                    "duplicate configured FPGA endpoint: " + fpga.endpoint);
            }
            fpga_names.push_back(fpga.name);
            fpga_endpoints.push_back(fpga.endpoint);
            executors.push_back(ExecutorSpec{
                "fpga-" + fpga.name, BackendKind::fpga, 0U, false,
                0U, false,
                std::nullopt, fpga});
        }
    }
    if (executors.empty()) {
        throw std::invalid_argument("executor selection produced no usable devices");
    }
    return executors;
}

std::vector<ExecutorSpec> apply_accelerator_cpu_policy(
    const std::vector<ExecutorSpec>& candidates,
    const std::vector<std::string>& initialized_accelerator_names)
{
    for (std::size_t index = 0; index < initialized_accelerator_names.size();
         ++index) {
        const std::string& name = initialized_accelerator_names[index];
        if (!contains_accelerator(candidates, name)) {
            throw std::invalid_argument(
                "initialized accelerator is not an executor candidate: " + name);
        }
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (initialized_accelerator_names[previous] == name) {
                throw std::invalid_argument(
                    "initialized accelerator list contains a duplicate: " +
                    name);
            }
        }
    }

    const bool accelerator_initialized =
        !initialized_accelerator_names.empty();
    std::vector<ExecutorSpec> selected;
    for (const ExecutorSpec& candidate : candidates) {
        if (candidate.backend_kind == BackendKind::cpu) {
            if (candidate.required || !accelerator_initialized) {
                selected.push_back(candidate);
            }
            continue;
        }
        selected.push_back(candidate);
    }
    if (selected.empty()) {
        throw std::invalid_argument("executor selection produced no usable devices");
    }
    return selected;
}

}  // namespace keysearcher
