/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Creation and recovery of the worker's durable anonymous identities.
 */
#include "worker_identity.hpp"

#include "platform.hpp"

#include <array>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace keysearcher::worker {
namespace {

std::string make_uuid_v4()
{
    std::array<unsigned char, 16> bytes{};
    keysearcher::platform::secure_random(bytes.data(), bytes.size());
    bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0FU) | 0x40U);
    bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3FU) | 0x80U);
    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (std::size_t index = 0; index < bytes.size(); ++index) {
        if (index == 4U || index == 6U || index == 8U || index == 10U) {
            output << '-';
        }
        output << std::setw(2) << static_cast<unsigned>(bytes[index]);
    }
    return output.str();
}

std::string base64url_credential()
{
    constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::array<unsigned char, 32> input{};
    keysearcher::platform::secure_random(input.data(), input.size());
    std::string output;
    output.reserve(43);
    std::uint32_t accumulator = 0;
    unsigned bits = 0;
    for (const unsigned char byte : input) {
        accumulator = static_cast<std::uint32_t>((accumulator << 8U) | byte);
        bits += 8U;
        while (bits >= 6U) {
            bits -= 6U;
            output.push_back(alphabet[(accumulator >> bits) & 0x3FU]);
        }
    }
    if (bits != 0U) {
        output.push_back(alphabet[(accumulator << (6U - bits)) & 0x3FU]);
    }
    return output;
}

bool has_uuid_format(std::string_view value)
{
    if (value.size() != 36U) {
        return false;
    }
    for (std::size_t index = 0; index < value.size(); ++index) {
        const bool separator =
            index == 8U || index == 13U || index == 18U || index == 23U;
        if ((separator && value[index] != '-') ||
            (!separator && std::isxdigit(static_cast<unsigned char>(value[index])) == 0)) {
            return false;
        }
    }
    return true;
}

}  // namespace

std::string uuid_v4()
{
    return make_uuid_v4();
}

bool looks_like_uuid(std::string_view value)
{
    return has_uuid_format(value);
}

void validate_node_identity(const keysearcher::NodeIdentity& identity)
{
    if (!looks_like_uuid(identity.node_id) || identity.credential.size() != 43U) {
        throw std::runtime_error("shared node state contains an invalid identity");
    }
}

keysearcher::WorkerIdentity load_or_create_identity(
    keysearcher::WorkerState& state, std::string_view backend_kind,
    const std::optional<keysearcher::NodeIdentity>& shared_node)
{
    const std::optional<keysearcher::WorkerIdentity> existing = state.identity();
    if (existing) {
        const keysearcher::WorkerIdentity& identity = *existing;
        if (!looks_like_uuid(identity.node_id) ||
            !looks_like_uuid(identity.executor_id) ||
            identity.credential.size() != 43U || identity.backend_kind.empty()) {
            throw std::runtime_error("worker state contains an invalid identity");
        }
        if (identity.backend_kind != backend_kind) {
            throw std::runtime_error(
                "worker state belongs to a " + identity.backend_kind +
                " executor, not the selected " + std::string(backend_kind) +
                " backend; use a separate state file for each executor");
        }
        if (shared_node &&
            (identity.node_id != shared_node->node_id ||
             identity.credential != shared_node->credential)) {
            throw std::runtime_error(
                "executor state belongs to a different shared node identity");
        }
        return identity;
    }
    const std::string node_id = shared_node ? shared_node->node_id : uuid_v4();
    const std::string credential =
        shared_node ? shared_node->credential : base64url_credential();
    const keysearcher::WorkerIdentity identity{
        node_id, uuid_v4(), credential, std::string(backend_kind)};
    state.store_identity(identity);
    return identity;
}

keysearcher::NodeIdentity load_or_create_shared_node(
    const std::filesystem::path& path)
{
    std::optional<keysearcher::NodeIdentity> identity =
        keysearcher::load_node_identity(path);
    if (!identity) {
        const keysearcher::NodeIdentity generated{uuid_v4(), base64url_credential()};
        try {
            keysearcher::create_node_identity(path, generated);
            identity = generated;
        } catch (...) {
            /* Another worker process may have won the atomic create. Preserve
             * other creation errors unless a complete identity now exists. */
            identity = keysearcher::load_node_identity(path);
            if (!identity) {
                throw;
            }
        }
    }
    validate_node_identity(*identity);
    return *identity;
}

}  // namespace keysearcher::worker
