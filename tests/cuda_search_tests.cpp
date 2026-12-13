/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA backend contract test. Hosts without a working CUDA device skip at
 * runtime, while CUDA-capable CI and release hardware compare boundary-group
 * enumeration and candidate reporting against the shared reference model.
 */
#include <keysearcher/cuda_backend.hpp>

#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

int main()
{
    const keysearcher::CudaDiscoveryResult discovery =
        keysearcher::discover_cuda_devices();
    if (discovery.devices.empty()) {
        std::cout << "CUDA search test skipped: no usable CUDA device\n";
        return 77;
    }
    const keysearcher::CudaDeviceInfo& device = discovery.devices.front();
    if (device.stable_id.rfind("cuda-", 0U) != 0U ||
        device.stable_id.size() != 37U || device.display_name.empty()) {
        std::cerr << "CUDA discovery did not provide stable device identity\n";
        return EXIT_FAILURE;
    }

    const std::unique_ptr<keysearcher::SearchBackend> backend =
        keysearcher::make_cuda_backend(device.device_index);
    if (backend->kind() != "cuda") {
        std::cerr << "CUDA backend exposes the wrong protocol kind\n";
        return EXIT_FAILURE;
    }
    if (backend->backend_version().empty() ||
        backend->configuration_fingerprint().empty()) {
        std::cerr << "CUDA backend does not expose configuration identity\n";
        return EXIT_FAILURE;
    }

    const keysearcher::cmd05::Key expected_key{};
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(expected_key);
    std::vector<keysearcher::cmd05::Key> matches;
    std::uint64_t completed_groups = 0;
    const keysearcher::SearchResult result = backend->search(
        0U, 1U, target,
        [&matches](const keysearcher::cmd05::Key& key) { matches.push_back(key); },
        [&completed_groups](std::uint64_t groups) { completed_groups = groups; });

    if (result.candidates_tested != keysearcher::cmd05::fibre_size(0U) ||
        result.candidates_found != matches.size() || matches.size() != 1U ||
        matches.front() != expected_key || completed_groups != 1U) {
        std::cerr << "CUDA boundary-fibre result disagrees with reference model\n";
        return EXIT_FAILURE;
    }

    /* Diagnostics report matching candidates but deliberately omit progress
     * reporting. Exercise that API shape because an empty std::function is a
     * valid optional callback and must not be invoked. */
    std::vector<keysearcher::cmd05::Key> diagnostic_matches;
    const keysearcher::SearchResult diagnostic_result = backend->search(
        0U, 1U, target,
        [&diagnostic_matches](const keysearcher::cmd05::Key& key) {
            diagnostic_matches.push_back(key);
        });
    if (diagnostic_result.candidates_tested !=
            keysearcher::cmd05::fibre_size(0U) ||
        diagnostic_result.candidates_found != diagnostic_matches.size() ||
        diagnostic_matches.size() != 1U ||
        diagnostic_matches.front() != expected_key) {
        std::cerr << "CUDA diagnostic search disagrees with reference model\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
