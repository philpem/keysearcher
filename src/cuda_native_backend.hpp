/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Internal entry points from the CUDA provider shim to the existing optimized
 * implementation. They are deliberately excluded from the public provider
 * contract; only cuda_provider.cpp may translate them across ABI v1.
 */
#ifndef KEYSEARCHER_CUDA_NATIVE_BACKEND_HPP
#define KEYSEARCHER_CUDA_NATIVE_BACKEND_HPP

#include <keysearcher/cuda_backend.hpp>

namespace keysearcher {

CudaDiscoveryResult discover_cuda_devices_native();
std::unique_ptr<SearchBackend> make_cuda_backend_native(unsigned device_index);

}  // namespace keysearcher

#endif
