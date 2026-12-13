/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Lifetime guard for the filesystem security boundary around one SQLite worker
 * database. Platform implementations prepare creation, reject unsafe existing
 * objects and protect files after SQLite opens them.
 */
#ifndef KEYSEARCHER_WORKER_STATE_SECURITY_HPP
#define KEYSEARCHER_WORKER_STATE_SECURITY_HPP

#include <filesystem>

namespace keysearcher {

class WorkerStateSecurity {
public:
    explicit WorkerStateSecurity(const std::filesystem::path& path);
    ~WorkerStateSecurity();

    void protect_opened_file(const std::filesystem::path& path);

    WorkerStateSecurity(const WorkerStateSecurity&) = delete;
    WorkerStateSecurity& operator=(const WorkerStateSecurity&) = delete;

private:
    bool process_mask_active_ = false;
};

}  // namespace keysearcher

#endif
