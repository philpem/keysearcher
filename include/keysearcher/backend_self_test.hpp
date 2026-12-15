/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Backend conformance checks above the SearchBackend interface. Cheap immutable
 * vectors exercise every backend. GPU startup additionally uses an ephemeral
 * random-key challenge constrained to a maximum-size fibre. This guarantees
 * that bounded accelerator implementations exercise work split across several
 * launches while the portable CMD05 reference independently validates
 * accounting, progress and candidate results.
 */
#ifndef KEYSEARCHER_BACKEND_SELF_TEST_HPP
#define KEYSEARCHER_BACKEND_SELF_TEST_HPP

#include <keysearcher/search_backend.hpp>

#include <array>
#include <cstdint>
#include <functional>

namespace keysearcher {

inline constexpr unsigned kBackendSmokeSelfTestVectorCount = 4U;
inline constexpr unsigned kBackendRandomizedSelfTestVectorCount = 2U;

struct BackendSelfTestVectorReport {
    std::uint64_t candidates_tested;
    std::uint64_t candidates_found;
};

struct BackendSelfTestReport {
    BackendSelfTestVectorReport positive;
    BackendSelfTestVectorReport negative;
};

struct BackendConformanceTestReport {
    BackendSelfTestReport smoke;
    BackendSelfTestReport maximum_fibre;
};

/* Reports completed diagnostic vectors. The total is fixed for each public
 * operation and callbacks run synchronously on the calling thread. */
using BackendSelfTestProgressCallback =
    std::function<void(unsigned completed_vectors, unsigned total_vectors)>;

/*
 * Map four random bytes to a key in a maximum-size fibre. The first three
 * bytes choose one member of the fibre, and the fourth is its centre byte.
 * Mirrored bytes are derived so each pair sums to 255.
 */
cmd05::Key make_maximum_fibre_challenge(
    const std::array<std::uint8_t, 4>& random_bytes);

/*
 * Run the immutable protocol-v2 positive and negative diagnostic vectors, a
 * three-fibre progress-contract interval, then repeat the positive vector to
 * detect state retained across searches. Success returns exact diagnostic
 * counts. A backend exception or disagreement with the reference
 * implementation throws std::runtime_error with vector and expected-result
 * context.
 *
 * This is local fault detection only. It creates no identity or durable state
 * and must not be treated as server trust, reputation or probation evidence.
 */
BackendSelfTestReport run_backend_self_test(const SearchBackend& backend);
BackendSelfTestReport run_backend_self_test(
    const SearchBackend& backend,
    const BackendSelfTestProgressCallback& progress_callback);

/*
 * Search the complete fibre containing challenge_key for its reference output,
 * then search a one-candidate fibre which is known not to match that output.
 * The caller must supply a newly generated key whose three mirrored byte pairs
 * each sum to 255, selecting a maximum-size fibre. Other keys are rejected.
 * The challenge must not be logged or persisted.
 *
 * Taking the challenge as an argument keeps entropy ownership at the process
 * boundary and makes the conformance contract independently testable. This
 * is still local fault detection, not proof that a remote node is honest.
 */
BackendSelfTestReport run_backend_randomized_self_test(
    const SearchBackend& backend, const cmd05::Key& challenge_key);
BackendSelfTestReport run_backend_randomized_self_test(
    const SearchBackend& backend, const cmd05::Key& challenge_key,
    const BackendSelfTestProgressCallback& progress_callback);

/*
 * Run the complete backend-independent conformance contract: immutable smoke
 * vectors, multi-fibre progress validation, a maximum-size positive fibre and
 * a separately proven negative. Unlike startup policy, this function is
 * suitable for every backend and lets a release tool qualify the exact
 * packaged executable without invoking provider-specific test binaries.
 */
BackendConformanceTestReport run_backend_conformance_test(
    const SearchBackend& backend, const cmd05::Key& challenge_key);

}  // namespace keysearcher

#endif
