/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Check that isolated GPU failures identify the appropriate host-owned driver
 * boundary while preserving the exact low-level diagnostic for debugging.
 */
#include "gpu_discovery_diagnostic.hpp"

#include <iostream>
#include <string>
#include <string_view>

namespace {

bool require_contains(std::string_view message, std::string_view expected)
{
    if (message.find(expected) != std::string_view::npos) {
        return true;
    }
    std::cerr << "GPU discovery diagnostic did not contain " << expected
              << "\nactual: " << message << '\n';
    return false;
}

}  // namespace

int main()
{
    const std::string cuda_detail =
        "cuda GPU provider: CUDA driver version is insufficient for CUDA runtime";
    const std::string cuda =
        keysearcher::worker::gpu_discovery_message(cuda_detail);
    if (!require_contains(cuda, "NVIDIA driver is too old") ||
        !require_contains(cuda, cuda_detail)) {
        return 1;
    }

    const std::string hip_detail =
        "GPU provider /app/libkeysearcher_gpu_hip.so rejected: "
        "libelf.so.1: cannot open shared object file";
    const std::string hip =
        keysearcher::worker::gpu_discovery_message(hip_detail);
    if (!require_contains(hip, "AMD HIP backend") ||
        !require_contains(hip, "amdgpu/KFD compute driver") ||
        !require_contains(hip, hip_detail)) {
        return 1;
    }

    const std::string sycl_detail =
        "GPU provider /app/libkeysearcher_gpu_sycl.so rejected: "
        "libze_loader.so.1: cannot open shared object file";
    const std::string sycl =
        keysearcher::worker::gpu_discovery_message(sycl_detail);
    if (!require_contains(sycl, "Intel SYCL backend") ||
        !require_contains(sycl, "Level Zero loader") ||
        !require_contains(sycl, sycl_detail)) {
        return 1;
    }

    const std::string generic_detail = "provider ABI table is incomplete";
    const std::string generic =
        keysearcher::worker::gpu_discovery_message(generic_detail);
    if (!require_contains(generic, "optional GPU provider") ||
        !require_contains(generic, generic_detail)) {
        return 1;
    }
    return 0;
}
