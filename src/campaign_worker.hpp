/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Durable campaign protocol session for one executor. The worker persists
 * assignments and evidence before network submission, replays exact requests
 * after outages and observes abandonment only at durable progress boundaries.
 */
#ifndef KEYSEARCHER_CAMPAIGN_WORKER_HPP
#define KEYSEARCHER_CAMPAIGN_WORKER_HPP

#include <keysearcher/search_backend.hpp>

#include "operator_log.hpp"
#include "worker_state.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace keysearcher::worker {

class IdleShutdown : public std::exception {
public:
    const char* what() const noexcept override;
};

/* One executor's durable control-plane session. The referenced state, backend
 * and log must outlive this object; assignment progress and evidence are
 * persisted before the corresponding network requests are attempted. */
class CampaignWorker {
public:
    enum class AssignmentResult {
        no_work,
        completed,
        // Assignment processing ended without a valid completion rate; the
        // executor may continue with another work request.
        released,
        abandoned,
    };

    CampaignWorker(std::string server, WorkerIdentity identity,
                   WorkerState& state, const SearchBackend& backend,
                   OperatorLog& log, std::string context,
                   std::optional<std::chrono::steady_clock::time_point>
                       campaign_deadline = std::nullopt);
    ~CampaignWorker();

    CampaignWorker(const CampaignWorker&) = delete;
    CampaignWorker& operator=(const CampaignWorker&) = delete;

    void register_worker(std::string_view hardware_model);
    /* Request optional owner-facing presentation metadata. This operation is
     * deliberately non-durable and must never gate compute registration. */
    std::optional<std::string> request_profile_path();
    void report_benchmark(
        std::string_view display_name,
        std::optional<std::uint64_t> measured_rate = std::nullopt);
    void replay_deferred_reports();
    AssignmentResult run_assignment();

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace keysearcher::worker

#endif
