/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Executor configuration tests protect stable instance naming because changing
 * a name silently selects a new state database and abandons resumable work.
 */
#include "executor_config.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

bool rejects_selection(std::string_view value)
{
    try {
        (void)keysearcher::parse_backend_selection(value);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

bool rejects_executor_selection(
    const keysearcher::ExecutorSelection& selection,
    const std::vector<keysearcher::DiscoveredGpu>& devices,
    unsigned cpu_threads = 1U)
{
    try {
        (void)keysearcher::resolve_executor_specs(
            selection, devices, cpu_threads, false);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

int main()
{
    using keysearcher::CpuAdmissionDecision;
    if (keysearcher::recommended_cpu_threads(12U, 6U) != 5U ||
        keysearcher::recommended_cpu_threads(20U, 14U) != 13U ||
        keysearcher::recommended_cpu_threads(8U, 0U) != 7U ||
        keysearcher::recommended_cpu_threads(1U, 1U) != 1U ||
        keysearcher::recommended_cpu_threads(0U, 0U) != 1U ||
        keysearcher::recommended_cpu_threads(1024U, 512U) !=
            keysearcher::kMaximumCpuThreads) {
        std::cerr << "default CPU concurrency policy mishandled topology\n";
        return EXIT_FAILURE;
    }
    if (keysearcher::evaluate_cpu_admission(50000U, 50000U, false) !=
            CpuAdmissionDecision::admit ||
        keysearcher::evaluate_cpu_admission(49999U, 50000U, false) !=
            CpuAdmissionDecision::skip ||
        keysearcher::evaluate_cpu_admission(49999U, 50000U, true) !=
            CpuAdmissionDecision::reject ||
        keysearcher::evaluate_cpu_admission(1U, 0U, true) !=
            CpuAdmissionDecision::admit) {
        std::cerr << "CPU admission policy mishandled a boundary\n";
        return EXIT_FAILURE;
    }
    const std::vector<keysearcher::BackendKind> selected =
        keysearcher::parse_backend_selection("cpu,cuda");
    if (selected.size() != 2U || selected[0] != keysearcher::BackendKind::cpu ||
        selected[1] != keysearcher::BackendKind::gpu) {
        std::cerr << "backend selection did not preserve requested order\n";
        return EXIT_FAILURE;
    }
    keysearcher::ExecutorSelection cpu_selection;
    cpu_selection.enable_gpus = false;
    const std::vector<keysearcher::ExecutorSpec> executors =
        keysearcher::resolve_executor_specs(cpu_selection, {}, 6U, true);
    if (executors.size() != 1U || executors[0].instance_name != "cpu" ||
        executors[0].backend_kind != keysearcher::BackendKind::cpu ||
        executors[0].cpu_threads != 6U || !executors[0].cpu_idle_priority ||
        executors[0].minimum_rate != keysearcher::kDefaultMinimumCpuRate ||
        executors[0].required ||
        executors[0].gpu_device || executors[0].fpga) {
        std::cerr << "executor selection did not produce stable instance specs\n";
        return EXIT_FAILURE;
    }
    keysearcher::ExecutorSelection required_cpu = cpu_selection;
    required_cpu.require_cpu = true;
    required_cpu.minimum_cpu_rate = 12345U;
    const std::vector<keysearcher::ExecutorSpec> required_cpu_executors =
        keysearcher::resolve_executor_specs(required_cpu, {}, 2U, false);
    if (required_cpu_executors.size() != 1U ||
        !required_cpu_executors[0].required ||
        required_cpu_executors[0].minimum_rate != 12345U) {
        std::cerr << "required CPU admission policy was not preserved\n";
        return EXIT_FAILURE;
    }
    if (!rejects_selection("") || !rejects_selection("cpu,cpu") ||
        !rejects_selection("bogus")) {
        std::cerr << "executor selection accepted an invalid backend list\n";
        return EXIT_FAILURE;
    }
    const std::vector<keysearcher::DiscoveredGpu> gpus{
        {{"cuda", 0U}, "cuda-aaaa", "GPU A"},
        {{"cuda", 2U}, "cuda-bbbb", "GPU B"},
        {{"hip", 7U}, "hip-cccc", "GPU C"},
    };
    keysearcher::ExecutorSelection gpu_selection;
    gpu_selection.gpu_ids.push_back("cuda-bbbb");
    gpu_selection.gpu_duty_cycle_percent = 65U;
    const std::vector<keysearcher::ExecutorSpec> selected_gpu =
        keysearcher::resolve_executor_specs(gpu_selection, gpus, 4U, false);
    if (selected_gpu.size() != 2U ||
        selected_gpu[1].instance_name != "gpu-cuda-bbbb" ||
        !selected_gpu[1].gpu_device ||
        selected_gpu[1].gpu_device->provider_name != "cuda" ||
        selected_gpu[1].gpu_device->provider_device_index != 2U ||
        selected_gpu[1].gpu_duty_cycle_percent != 65U) {
        std::cerr << "stable GPU selection did not preserve its provider index\n";
        return EXIT_FAILURE;
    }
    keysearcher::ExecutorSelection cuda_only;
    cuda_only.enable_cpu = false;
    cuda_only.gpu_provider_names.push_back("cuda");
    const std::vector<keysearcher::ExecutorSpec> selected_cuda =
        keysearcher::resolve_executor_specs(cuda_only, gpus, 1U, false);
    if (selected_cuda.size() != 2U || !selected_cuda[0].gpu_device ||
        selected_cuda[0].gpu_device->provider_name != "cuda" ||
        !selected_cuda[1].gpu_device ||
        selected_cuda[1].gpu_device->provider_name != "cuda") {
        std::cerr << "provider filter did not preserve legacy CUDA selection\n";
        return EXIT_FAILURE;
    }
    keysearcher::ExecutorSelection missing_gpu;
    missing_gpu.gpu_ids.push_back("cuda-missing");
    keysearcher::ExecutorSelection required_gpu;
    required_gpu.enable_cpu = false;
    required_gpu.require_gpu = true;
    const std::vector<keysearcher::DiscoveredGpu> duplicate_gpus{
        gpus[0], gpus[0]};
    keysearcher::ExecutorSelection duplicate_selection;
    duplicate_selection.gpu_ids = {"cuda-aaaa", "cuda-aaaa"};
    keysearcher::ExecutorSelection invalid_duty_cycle;
    invalid_duty_cycle.gpu_duty_cycle_percent = 4U;
    if (!rejects_executor_selection(missing_gpu, gpus) ||
        !rejects_executor_selection(required_gpu, {}) ||
        !rejects_executor_selection(keysearcher::ExecutorSelection{},
                                    duplicate_gpus) ||
        !rejects_executor_selection(duplicate_selection, gpus) ||
        !rejects_executor_selection(invalid_duty_cycle, gpus) ||
        !rejects_executor_selection(cpu_selection, {}, 0U) ||
        !rejects_executor_selection(cpu_selection, {}, 257U)) {
        std::cerr << "GPU selection accepted missing or duplicate devices\n";
        return EXIT_FAILURE;
    }
    const keysearcher::ConfiguredFpga parsed_fpga =
        keysearcher::parse_fpga_configuration(
            "fpga-a=uart:/dev/serial/by-id/example");
    keysearcher::ExecutorSelection fpga_selection;
    fpga_selection.enable_cpu = false;
    fpga_selection.enable_gpus = false;
    fpga_selection.fpgas.push_back(parsed_fpga);
    const std::vector<keysearcher::ExecutorSpec> fpga_executors =
        keysearcher::resolve_executor_specs(fpga_selection, {}, 1U, false);
    if (fpga_executors.size() != 1U ||
        fpga_executors[0].instance_name != "fpga-fpga-a" ||
        fpga_executors[0].backend_kind != keysearcher::BackendKind::fpga ||
        !fpga_executors[0].fpga ||
        fpga_executors[0].fpga->endpoint != "/dev/serial/by-id/example") {
        std::cerr << "FPGA configuration did not produce a stable executor\n";
        return EXIT_FAILURE;
    }
    keysearcher::ExecutorSelection duplicate_fpga = fpga_selection;
    duplicate_fpga.fpgas.push_back(parsed_fpga);
    if (!rejects_executor_selection(duplicate_fpga, {}) ||
        !rejects_selection("cpu,fpga,fpga")) {
        std::cerr << "FPGA selection accepted duplicate configuration\n";
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher executor-configuration tests passed\n";
    return EXIT_SUCCESS;
}
