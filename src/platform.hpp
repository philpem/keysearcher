/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Operating-system services used by worker orchestration. Cryptographic
 * randomness, CPU thread priority and private state-directory creation live here
 * so networking and compute code do not accumulate platform conditionals.
 */
#ifndef KEYSEARCHER_PLATFORM_HPP
#define KEYSEARCHER_PLATFORM_HPP

#include <cstddef>
#include <filesystem>
#include <string>

#include "diagnostic_system_information.hpp"

namespace keysearcher::platform {

/* Process-wide shutdown state. The first interactive or service-manager
 * request asks workers to finish their current assignments. A later request
 * asks them to abandon at the next durable progress boundary. */
enum class ShutdownRequest : unsigned {
    none = 0U,
    drain = 1U,
    abandon = 2U,
};

void install_shutdown_handlers();
ShutdownRequest shutdown_request() noexcept;
/* Request process-wide shutdown from worker supervision. Unlike signal
 * handlers, this entry point is safe to call concurrently from executor
 * threads. Requests only escalate; a drain request cannot cancel abandonment. */
void request_shutdown(ShutdownRequest request) noexcept;

void secure_random(void* destination, std::size_t size);
void apply_cpu_priority(bool idle_priority);
void prepare_private_state_directory(const std::filesystem::path& path);
bool requires_private_state_directory();
bool cpu_supports_avx2();
/* Return the processor product name reported by the native operating-system
 * interface. The result is local presentation metadata, not a stable device
 * identifier. */
std::string cpu_model_name();
DiagnosticSystemInformation diagnostic_system_information();

/* Return an owner-local directory suitable for durable node credentials and
 * executor databases. The path follows the native per-user state convention;
 * callers remain responsible for creating and protecting it. */
std::filesystem::path default_state_directory();

struct CpuTopology {
    unsigned logical_processors;
    unsigned physical_cores;
};

/* Describe processors available to this process. A zero physical-core count
 * means that the operating system did not expose reliable topology data. */
CpuTopology available_cpu_topology();

/* Create a new owner-only regular file and durably write its complete
 * contents. Existing files are never replaced. */
void write_private_file_exclusive(const std::filesystem::path& path,
                                  const std::string& contents);

}  // namespace keysearcher::platform

#endif
