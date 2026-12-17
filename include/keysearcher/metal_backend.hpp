/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Built-in Metal provider entry point. Metal runtime objects remain private to
 * the implementation and the worker consumes the ordinary GPU-provider ABI.
 */
#pragma once

#include <keysearcher/gpu_provider.h>

namespace keysearcher {

keysearcher_gpu_provider_v2 builtin_metal_provider();

}  // namespace keysearcher
