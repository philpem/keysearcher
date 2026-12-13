/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * CUDA backend contract test. Hosts without a working CUDA device skip at
 * runtime, while CUDA-capable CI and release hardware compare boundary-group
 * enumeration and candidate reporting against the shared reference model.
 */
#include <keysearcher/cuda_backend.hpp>

#include <algorithm>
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

    /* A central fibre spans several bounded kernel launches. Progress must
     * describe only complete fibres: publishing zero after an intermediate
     * launch would make a durable checkpoint regress or repeat work. */
    const keysearcher::cmd05::Key large_fibre_key = {
        0x80U, 0x80U, 0x80U, 0x42U, 0x7FU, 0x7FU, 0x7FU,
    };
    const std::uint64_t large_fibre_group =
        keysearcher::cmd05::encode_fibre_group(large_fibre_key);
    const keysearcher::cmd05::Output large_fibre_target =
        keysearcher::cmd05::transform(large_fibre_key);
    std::vector<keysearcher::cmd05::Key> large_fibre_matches;
    std::vector<std::uint64_t> progress_updates;
    const keysearcher::SearchResult large_fibre_result = backend->search(
        large_fibre_group, large_fibre_group + 1U, large_fibre_target,
        [&large_fibre_matches](const keysearcher::cmd05::Key& key) {
            large_fibre_matches.push_back(key);
        },
        [&progress_updates](std::uint64_t groups) {
            progress_updates.push_back(groups);
        });
    if (large_fibre_result.candidates_tested !=
            keysearcher::cmd05::fibre_size(large_fibre_group) ||
        std::find(large_fibre_matches.begin(), large_fibre_matches.end(),
                  large_fibre_key) == large_fibre_matches.end() ||
        progress_updates != std::vector<std::uint64_t>{1U}) {
        std::cerr << "CUDA multi-launch fibre progress is not monotonic\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
