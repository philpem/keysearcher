/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Privacy-boundary and schema tests for opt-in field diagnostic bundles.
 */
#include "field_diagnostics.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

keysearcher::BackendConformanceTestReport sample_conformance()
{
    return keysearcher::BackendConformanceTestReport{
        {{10U, 1U}, {10U, 0U}},
        {{4096U, 1U}, {4096U, 0U}},
    };
}

void test_privacy_and_schema()
{
    const std::string credential =
        "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789-credential";
    keysearcher::FieldDiagnosticBundle bundle{
        "2026-12-14T09:00:00Z", "fail", "0.8.0",
        "0123456789abcdef0123456789abcdef01234567",
        "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        "123e4567-e89b-12d3-a456-426614174000",
        {"Linux", "6.1.0", "x86_64", "glibc 2.39"},
        {"load /home/alice/private/provider.so failed for " + credential +
         " at 0000:65:00.0 device 0123456789abcdef0123456789abcdef"},
        {keysearcher::FieldDiagnosticExecutor{
            "hip", "amd-gcn-11.0", "hip-bitslice-v1", "bounded-class",
            keysearcher::gpu::kHipExecutionProfile, 1234U, "fail",
            "device_creation", "runtime_driver_or_device_creation_failure",
            {"outer: inner at C:\\Users\\Alice\\secret and UUID "
             "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"},
            std::nullopt, std::nullopt, 12U, 0U,
            "not_repeated_device_creation_failed"}}};

    const std::string json =
        keysearcher::serialize_field_diagnostic_bundle(bundle);
    require(json.find("\"schema_version\":1") != std::string::npos,
            "schema version missing");
    require(json.find(*bundle.node_id) != std::string::npos,
            "configured node UUID missing");
    require(json.find("/home/alice") == std::string::npos,
            "POSIX path leaked");
    require(json.find("C:\\\\Users") == std::string::npos,
            "Windows path leaked");
    require(json.find(credential) == std::string::npos,
            "credential-like value leaked");
    require(json.find("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee") ==
                std::string::npos,
            "physical UUID leaked");
    require(json.find("[redacted-") != std::string::npos,
            "redaction marker missing");
}

void test_conformance_and_absent_node()
{
    keysearcher::FieldDiagnosticExecutor executor;
    executor.provider_kind = "sycl";
    executor.device_class = "intel-level-zero-gpu";
    executor.backend_version = "sycl-bitslice-v1";
    executor.configuration_fingerprint = "class-v1";
    executor.execution_profile = keysearcher::gpu::kSyclExecutionProfile;
    executor.maximum_device_allocation_bytes = 4096U;
    executor.status = "pass";
    executor.first_run = sample_conformance();
    executor.repeated_run = sample_conformance();
    executor.repeatability = "two_fresh_backends_passed";
    const keysearcher::FieldDiagnosticBundle bundle{
        "2026-12-14T09:00:00Z", "pass", "test", "unknown",
        "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        std::nullopt, {"Linux", "test", "x86_64", "glibc test"}, {},
        {executor}};
    const std::string json =
        keysearcher::serialize_field_diagnostic_bundle(bundle);
    require(json.find("\"node_uuid\":null") != std::string::npos,
            "absent node UUID was not null");
    require(json.find("backend-conformance-v1") != std::string::npos,
            "vector identifier missing");
    require(json.find("\"maximum_work_records\":1024") !=
                std::string::npos,
            "launch geometry missing");
    require(keysearcher::diagnostic_device_class("metal", 9U, 0U) ==
                "apple-metal-9",
            "Metal device class mismatch");
    const auto metal_profile =
        keysearcher::diagnostic_execution_profile("metal");
    require(metal_profile.work_group_size == 128U &&
                metal_profile.maximum_work_records == 512U,
            "Metal execution profile mismatch");
}

void test_truncation_and_validation()
{
    const std::string sanitized =
        keysearcher::sanitize_field_diagnostic_text(std::string(800U, 'x'));
    require(sanitized.size() <= 256U, "sanitized text exceeds bound");
    require(sanitized.find("[truncated]") != std::string::npos,
            "truncation marker missing");

    keysearcher::FieldDiagnosticBundle malformed{
        "2026-12-14T09:00:00Z", "fail", "test", "unknown",
        "not-a-digest",
        std::nullopt,
        {"Linux", "test", "x86_64", "glibc test"}, {}, {}};
    bool rejected = false;
    try {
        (void)keysearcher::serialize_field_diagnostic_bundle(malformed);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "malformed digest was accepted");

    keysearcher::FieldDiagnosticBundle malformed_provider{
        "2026-12-14T09:00:00Z", "fail", "test", "unknown",
        "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        std::nullopt, {"Linux", "test", "x86_64", "glibc test"},
        {std::string("provider-") + static_cast<char>(0xFF)}, {}};
    const std::string provider_json =
        keysearcher::serialize_field_diagnostic_bundle(malformed_provider);
    require(provider_json.find("\\u00ff") != std::string::npos,
            "non-UTF-8 provider diagnostic was not escaped");
}

}  // namespace

int main()
{
    try {
        test_privacy_and_schema();
        test_conformance_and_absent_node();
        test_truncation_and_validation();
    } catch (const std::exception& error) {
        std::cerr << "field diagnostics test failed: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
