/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Durable identity shared by every executor on one physical node. The file is
 * deliberately separate from executor SQLite databases so CPU, CUDA and FPGA
 * workers can recover assignments independently while authenticating as one
 * node. The implementation uses an owner-only, atomically created fixed-format
 * file and rejects symbolic links.
 */
#ifndef KEYSEARCHER_NODE_STATE_HPP
#define KEYSEARCHER_NODE_STATE_HPP

#include <filesystem>
#include <optional>
#include <string>

namespace keysearcher {

struct NodeIdentity {
    std::string node_id;
    std::string credential;
};

std::optional<NodeIdentity> load_node_identity(
    const std::filesystem::path& path);
void create_node_identity(const std::filesystem::path& path,
                          const NodeIdentity& identity);

}  // namespace keysearcher

#endif
