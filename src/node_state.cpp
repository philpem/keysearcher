/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Owner-only shared node identity file. A small fixed text format keeps manual
 * recovery possible without introducing a second database. Creation is atomic:
 * concurrent first starts either create the complete file or observe EEXIST and
 * load the winner on retry. Existing files must be regular, non-symlink files
 * with no group or other permissions.
 */
#include "node_state.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string_view>

namespace keysearcher {
namespace {

constexpr std::string_view kHeader = "keysearcher-node-v1\n";
constexpr std::size_t kMaximumIdentityBytes = 256U;

class FileDescriptor {
public:
    explicit FileDescriptor(int descriptor) : descriptor_(descriptor)
    {
    }

    ~FileDescriptor()
    {
        if (descriptor_ >= 0) {
            close(descriptor_);
        }
    }

    int get() const
    {
        return descriptor_;
    }

    void close_checked(const std::filesystem::path& path)
    {
        const int descriptor = descriptor_;
        descriptor_ = -1;
        if (close(descriptor) != 0) {
            throw std::runtime_error("cannot close node identity " + path.string() +
                                     ": " + std::strerror(errno));
        }
    }

    FileDescriptor(const FileDescriptor&) = delete;
    FileDescriptor& operator=(const FileDescriptor&) = delete;

private:
    int descriptor_;
};

void verify_open_file(int descriptor, const std::filesystem::path& path)
{
    struct stat metadata {};
    if (fstat(descriptor, &metadata) != 0) {
        throw std::runtime_error("cannot inspect open node identity " + path.string() +
                                 ": " + std::strerror(errno));
    }
    if (!S_ISREG(metadata.st_mode) || (metadata.st_mode & 0077) != 0) {
        throw std::runtime_error(
            "node identity must be a regular file accessible only by its owner: " +
            path.string());
    }
}

void sync_parent_directory(const std::filesystem::path& path)
{
    std::filesystem::path parent = path.parent_path();
    if (parent.empty()) {
        parent = ".";
    }
    FileDescriptor directory(
        open(parent.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW));
    if (directory.get() < 0) {
        throw std::runtime_error("cannot open node-state directory " +
                                 parent.string() + ": " + std::strerror(errno));
    }
    if (fsync(directory.get()) != 0) {
        throw std::runtime_error("cannot sync node-state directory " +
                                 parent.string() + ": " + std::strerror(errno));
    }
}

std::string read_contents(int descriptor, const std::filesystem::path& path)
{
    std::array<char, kMaximumIdentityBytes + 1U> buffer{};
    std::size_t used = 0;
    for (;;) {
        const ssize_t count = read(descriptor, buffer.data() + used,
                                   buffer.size() - used);
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("cannot read node identity " + path.string() +
                                     ": " + std::strerror(errno));
        }
        if (count == 0) {
            return std::string(buffer.data(), used);
        }
        used += static_cast<std::size_t>(count);
        if (used == buffer.size()) {
            throw std::runtime_error("node identity is too large: " + path.string());
        }
    }
}

NodeIdentity parse_identity(std::string_view contents,
                            const std::filesystem::path& path)
{
    if (contents.substr(0, kHeader.size()) != kHeader) {
        throw std::runtime_error("node identity has an invalid header: " +
                                 path.string());
    }
    contents.remove_prefix(kHeader.size());
    const std::size_t node_end = contents.find('\n');
    if (node_end == std::string_view::npos) {
        throw std::runtime_error("node identity omits its credential: " +
                                 path.string());
    }
    const std::string node_id(contents.substr(0, node_end));
    contents.remove_prefix(node_end + 1U);
    const std::size_t credential_end = contents.find('\n');
    if (credential_end == std::string_view::npos ||
        credential_end + 1U != contents.size()) {
        throw std::runtime_error("node identity has invalid trailing data: " +
                                 path.string());
    }
    const std::string credential(contents.substr(0, credential_end));
    if (node_id.empty() || credential.empty()) {
        throw std::runtime_error("node identity contains an empty field: " +
                                 path.string());
    }
    return NodeIdentity{node_id, credential};
}

void write_all(int descriptor, std::string_view contents,
               const std::filesystem::path& path)
{
    std::size_t written = 0;
    while (written < contents.size()) {
        const ssize_t count = write(descriptor, contents.data() + written,
                                    contents.size() - written);
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            throw std::runtime_error("cannot write node identity " + path.string() +
                                     ": " + std::strerror(errno));
        }
        written += static_cast<std::size_t>(count);
    }
}

}  // namespace

std::optional<NodeIdentity> load_node_identity(const std::filesystem::path& path)
{
    struct stat metadata {};
    if (lstat(path.c_str(), &metadata) != 0) {
        if (errno == ENOENT) {
            return std::nullopt;
        }
        throw std::runtime_error("cannot inspect node identity " + path.string() +
                                 ": " + std::strerror(errno));
    }
    FileDescriptor file(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    if (file.get() < 0) {
        throw std::runtime_error("cannot open node identity " + path.string() +
                                 ": " + std::strerror(errno));
    }
    verify_open_file(file.get(), path);
    return parse_identity(read_contents(file.get(), path), path);
}

void create_node_identity(const std::filesystem::path& path,
                          const NodeIdentity& identity)
{
    if (identity.node_id.empty() || identity.credential.empty() ||
        identity.node_id.find('\n') != std::string::npos ||
        identity.credential.find('\n') != std::string::npos) {
        throw std::invalid_argument("node identity fields must be non-empty lines");
    }
    const std::string contents = std::string(kHeader) + identity.node_id + "\n" +
                                 identity.credential + "\n";
    FileDescriptor file(open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC |
                                               O_NOFOLLOW,
                             S_IRUSR | S_IWUSR));
    if (file.get() < 0) {
        throw std::runtime_error("cannot create node identity " + path.string() +
                                 ": " + std::strerror(errno));
    }
    try {
        write_all(file.get(), contents, path);
        if (fsync(file.get()) != 0) {
            throw std::runtime_error("cannot sync node identity " + path.string() +
                                     ": " + std::strerror(errno));
        }
        file.close_checked(path);
        sync_parent_directory(path);
    } catch (...) {
        unlink(path.c_str());
        throw;
    }
}

}  // namespace keysearcher
