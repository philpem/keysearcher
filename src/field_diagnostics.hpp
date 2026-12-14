/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Schema and privacy boundary for opt-in field diagnostic bundles. The worker
 * supplies only deliberately selected data; serialization additionally
 * redacts common path and physical-identifier forms and enforces hard size
 * limits before a report can be written.
 */
#ifndef KEYSEARCHER_FIELD_DIAGNOSTICS_HPP
#define KEYSEARCHER_FIELD_DIAGNOSTICS_HPP

#include <keysearcher/backend_self_test.hpp>

#include "diagnostic_system_information.hpp"
#include "gpu/execution_profiles.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace keysearcher {

struct FieldDiagnosticExecutor {
    std::string provider_kind;
    std::string device_class;
    std::string backend_version;
    std::string configuration_fingerprint;
    gpu::ExecutionProfile execution_profile{};
    std::uint64_t maximum_device_allocation_bytes = 0U;
    std::string status;
    std::string failed_stage;
    std::string failure_class;
    std::vector<std::string> error_chain;
    std::optional<BackendConformanceTestReport> first_run;
    std::optional<BackendConformanceTestReport> repeated_run;
    std::uint64_t first_run_duration_ms = 0U;
    std::uint64_t repeated_run_duration_ms = 0U;
    std::string repeatability;
};

struct FieldDiagnosticBundle {
    std::string captured_at_utc;
    std::string status;
    std::string worker_version;
    std::string source_revision;
    std::string artifact_sha256;
    std::optional<std::string> node_id;
    DiagnosticSystemInformation system;
    std::vector<std::string> discovery_diagnostics;
    std::vector<FieldDiagnosticExecutor> executors;
};

/* Provider strings cross an untrusted plugin boundary and may contain local
 * paths or physical identifiers. Sanitization is deterministic and bounded;
 * the node UUID is serialized through its own validated field instead. */
std::string sanitize_field_diagnostic_text(std::string_view value);

gpu::ExecutionProfile diagnostic_execution_profile(
    std::string_view provider_kind);
std::uint64_t diagnostic_maximum_device_allocation_bytes(
    std::string_view provider_kind);
std::string diagnostic_device_class(std::string_view provider_kind,
                                    unsigned compute_major,
                                    unsigned compute_minor);

/* Returns one schema-v1 JSON document or throws if a required digest/revision,
 * status, or node identity is malformed. Output is limited to 64 KiB. */
std::string serialize_field_diagnostic_bundle(
    const FieldDiagnosticBundle& bundle);

}  // namespace keysearcher

#endif
