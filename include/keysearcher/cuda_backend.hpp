/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA provider discovery and backend construction. Provider-specific device
 * evidence stays outside the common SearchBackend contract; orchestration
 * converts it into generic executor specifications after discovery.
 */
#ifndef KEYSEARCHER_CUDA_BACKEND_HPP
#define KEYSEARCHER_CUDA_BACKEND_HPP

#include <keysearcher/gpu_provider.h>
#include <keysearcher/search_backend.hpp>

#include <memory>
#include <string>
#include <vector>

namespace keysearcher {

struct CudaDeviceInfo {
    unsigned device_index;
    std::string stable_id;
    std::string display_name;
    int compute_major;
    int compute_minor;
};

struct CudaDiscoveryResult {
    std::vector<CudaDeviceInfo> devices;
    std::vector<std::string> warnings;
};

CudaDiscoveryResult discover_cuda_devices();
std::unique_ptr<SearchBackend> make_cuda_backend(unsigned device_index = 0U);

/* Return the statically linked CUDA provider table for registration in the
 * common GPU provider registry. The function pointers have process lifetime. */
keysearcher_gpu_provider_v1 builtin_cuda_provider();

}  // namespace keysearcher

#endif
