/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Durable node and executor identity management. Node credentials are created
 * once and validated at the persistence boundary; executor identities retain
 * their backend binding across restarts.
 */
#ifndef KEYSEARCHER_WORKER_IDENTITY_HPP
#define KEYSEARCHER_WORKER_IDENTITY_HPP

#include "node_state.hpp"
#include "worker_state.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace keysearcher::worker {

std::string uuid_v4();
bool looks_like_uuid(std::string_view value);
void validate_node_identity(const NodeIdentity& identity);
/* Recover an executor identity or create it atomically in WorkerState. A shared
 * node, when supplied, must match any existing executor binding. */
WorkerIdentity load_or_create_identity(
    WorkerState& state, std::string_view backend_kind,
    const std::optional<NodeIdentity>& shared_node);
/* Load a shared node file or win its exclusive creation race. */
NodeIdentity load_or_create_shared_node(const std::filesystem::path& path);

}  // namespace keysearcher::worker

#endif
