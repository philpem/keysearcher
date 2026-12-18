/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Built-in Metal provider entry point. Metal runtime objects remain private to
 * the implementation and the worker consumes the ordinary GPU-provider ABI.
 */
#pragma once

#include <keysearcher/gpu_performance_provider.h>
#include <keysearcher/gpu_provider.h>

namespace keysearcher {

keysearcher_gpu_provider_v2 builtin_metal_provider();
keysearcher_gpu_performance_provider_v2 builtin_metal_performance_provider();

}  // namespace keysearcher
