/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Offline GPU field-diagnostic orchestration. Diagnostic runs are repeated
 * after failure to establish reproducibility, then serialized without any
 * automatic upload.
 */
#ifndef KEYSEARCHER_FIELD_DIAGNOSTIC_RUNNER_HPP
#define KEYSEARCHER_FIELD_DIAGNOSTIC_RUNNER_HPP

#include "gpu_device.hpp"
#include "gpu_provider_registry.hpp"
#include "operator_log.hpp"
#include "worker_cli.hpp"

#include <vector>

namespace keysearcher::worker {

/* Run selected devices without contacting the control plane, write the
 * requested diagnostic bundle and return whether every selected device passed.
 * The provider registry remains owned by the caller. */
bool run_field_diagnostics(
    OperatorLog& log, const Options& options,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers);

}  // namespace keysearcher::worker

#endif
