/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Operating-system services used by worker orchestration. Cryptographic
 * randomness, process priority and private state-directory creation live here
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
enum class ShutdownRequest {
    none,
    drain,
    abandon,
};

void install_shutdown_handlers();
ShutdownRequest shutdown_request() noexcept;

void secure_random(void* destination, std::size_t size);
void apply_cpu_priority(bool idle_priority);
void prepare_private_state_directory(const std::filesystem::path& path);
bool requires_private_state_directory();
bool cpu_supports_avx2();
DiagnosticSystemInformation diagnostic_system_information();

/* Create a new owner-only regular file and durably write its complete
 * contents. Existing files are never replaced. */
void write_private_file_exclusive(const std::filesystem::path& path,
                                  const std::string& contents);

}  // namespace keysearcher::platform

#endif
