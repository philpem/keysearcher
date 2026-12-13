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

namespace keysearcher::platform {

void secure_random(void* destination, std::size_t size);
void apply_cpu_priority(bool idle_priority);
void prepare_private_state_directory(const std::filesystem::path& path);
bool requires_private_state_directory();
bool cpu_supports_avx2();

}  // namespace keysearcher::platform

#endif
