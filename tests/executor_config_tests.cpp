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

bool rejects_specs(const std::vector<keysearcher::BackendKind>& selected,
                   unsigned cpu_threads)
{
    try {
        (void)keysearcher::resolve_executor_specs(selected, cpu_threads, false);
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

}  // namespace

int main()
{
    const std::vector<keysearcher::BackendKind> selected =
        keysearcher::parse_backend_selection("cpu,cuda");
    const std::vector<keysearcher::ExecutorSpec> executors =
        keysearcher::resolve_executor_specs(selected, 6U, true);
    if (executors.size() != 2U || executors[0].instance_name != "cpu" ||
        executors[0].backend_kind != keysearcher::BackendKind::cpu ||
        executors[0].cpu_threads != 6U || !executors[0].cpu_idle_priority ||
        executors[1].instance_name != "cuda" ||
        executors[1].backend_kind != keysearcher::BackendKind::cuda ||
        executors[1].cpu_threads != 0U || executors[1].cpu_idle_priority) {
        std::cerr << "executor selection did not produce stable instance specs\n";
        return EXIT_FAILURE;
    }
    if (!rejects_selection("") || !rejects_selection("cpu,cpu") ||
        !rejects_selection("fpga")) {
        std::cerr << "executor selection accepted an invalid backend list\n";
        return EXIT_FAILURE;
    }
    if (!rejects_specs({}, 1U) ||
        !rejects_specs(
            {keysearcher::BackendKind::cpu, keysearcher::BackendKind::cpu}, 1U) ||
        !rejects_specs({keysearcher::BackendKind::cpu}, 0U) ||
        !rejects_specs({keysearcher::BackendKind::cpu}, 257U)) {
        std::cerr << "executor resolution accepted an invalid instance set\n";
        return EXIT_FAILURE;
    }
    std::cout << "keysearcher executor-configuration tests passed\n";
    return EXIT_SUCCESS;
}
