/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Small, deterministic backend qualification above the SearchBackend
 * interface. The same vectors exercise CPU, accelerator-provider and FPGA
 * implementations while the portable CMD05 reference independently validates
 * their accounting, progress and candidate results.
 */
#ifndef KEYSEARCHER_BACKEND_SELF_TEST_HPP
#define KEYSEARCHER_BACKEND_SELF_TEST_HPP

#include <keysearcher/search_backend.hpp>

#include <cstdint>

namespace keysearcher {

struct BackendSelfTestVectorReport {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

struct BackendSelfTestReport {
    BackendSelfTestVectorReport positive;
    BackendSelfTestVectorReport negative;
};

/*
 * Run the immutable protocol-v2 positive and negative diagnostic vectors.
 * Success returns exact per-vector counts. A backend exception or disagreement
 * with the reference implementation throws std::runtime_error with vector and
 * expected-result context.
 *
 * This is local fault detection only. It creates no identity or durable state
 * and must not be treated as server trust, reputation or probation evidence.
 */
BackendSelfTestReport run_backend_self_test(const SearchBackend& backend);

}  // namespace keysearcher

#endif
