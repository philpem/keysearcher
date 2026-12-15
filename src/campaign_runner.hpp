/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Campaign-mode orchestration for one or more executors. This module owns the
 * curl runtime, shutdown handlers, shared node lifetime and executor futures.
 */
#ifndef KEYSEARCHER_CAMPAIGN_RUNNER_HPP
#define KEYSEARCHER_CAMPAIGN_RUNNER_HPP

#include "executor_config.hpp"
#include "gpu_device.hpp"
#include "gpu_provider_registry.hpp"
#include "operator_log.hpp"
#include "worker_cli.hpp"

#include <vector>

namespace keysearcher::worker {

/* Run campaign mode to completion. The call owns process-wide network and
 * shutdown services, logs the durable node UUID once and returns false if no
 * executor was admitted or any executor failed. */
bool run_campaign(
    OperatorLog& log, const Options& options,
    const std::vector<ExecutorSpec>& executor_specs,
    const std::vector<DiscoveredGpu>& discovered_gpus,
    const GpuProviderRegistry& gpu_providers);

}  // namespace keysearcher::worker

#endif
