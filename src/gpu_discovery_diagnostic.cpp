/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Operator-facing context for isolated GPU discovery failures. Provider names
 * and installed filenames are stable package interfaces, so they identify the
 * relevant host requirement without interpreting unstable vendor error text.
 */
#include "gpu_discovery_diagnostic.hpp"

namespace keysearcher::worker {
namespace {

bool contains(std::string_view text, std::string_view fragment)
{
    return text.find(fragment) != std::string_view::npos;
}

std::string with_detail(std::string_view summary, std::string_view detail)
{
    return std::string(summary) + " Details: " + std::string(detail);
}

}  // namespace

std::string gpu_discovery_message(std::string_view detail)
{
    if (contains(detail, "CUDA driver version is insufficient")) {
        return with_detail(
            "CUDA is installed, but the NVIDIA driver is too old for this "
            "Keysearcher build. Update the driver or use CPU-only mode; "
            "continuing without CUDA devices.",
            detail);
    }
    if (contains(detail, "libkeysearcher_gpu_hip.so") ||
        contains(detail, "hip GPU provider")) {
        return with_detail(
            "The AMD HIP backend could not be used. The AppImage supplies its "
            "HIP application runtime; the host must supply a compatible "
            "amdgpu/KFD compute driver, device permissions and low-level "
            "system libraries. Continuing with the remaining devices.",
            detail);
    }
    if (contains(detail, "libkeysearcher_gpu_sycl.so") ||
        contains(detail, "sycl GPU provider")) {
        return with_detail(
            "The Intel SYCL backend could not be used. The AppImage supplies "
            "its SYCL application runtime; the host must supply the Level Zero "
            "loader, a hardware-matched Intel compute driver and device "
            "permissions. Continuing with the remaining devices.",
            detail);
    }
    return with_detail(
        "An optional GPU provider could not be used; continuing discovery "
        "with the remaining devices.",
        detail);
}

}  // namespace keysearcher::worker
