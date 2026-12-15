/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Generic backend self-test implementation. Immutable one-candidate vectors
 * provide a cheap smoke test for every backend. A small multi-fibre interval
 * checks progress semantics. GPU startup also searches a maximum-size fibre
 * containing an ephemeral random key, which forces bounded accelerators to
 * cross launch boundaries before real work is accepted.
 */
#include <keysearcher/backend_self_test.hpp>

#include <array>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace keysearcher {
namespace {

struct SelfTestVector {
    std::string_view name;
    std::uint64_t first_group;
    std::uint64_t end_group;
    cmd05::Output target;
    std::optional<cmd05::Key> expected_candidate;
    bool allow_additional_candidates;
};

/* These are the control-plane protocol-v2 diagnostics. Keep the target and
 * intervals literal so a defect in the portable transform cannot silently
 * redefine the test presented to an optimized backend. */
constexpr cmd05::Output kDiagnosticTarget = {
    0xEEU, 0xF6U, 0xB0U, 0x57U, 0xF9U, 0x2CU, 0x76U, 0x92U,
};
constexpr cmd05::Key kZeroKey{};
constexpr std::array<SelfTestVector, 4> kSelfTestVectors = {{
    {"smoke-positive", 0U, 1U, kDiagnosticTarget, kZeroKey, false},
    {"smoke-negative", 1U, 2U, kDiagnosticTarget, std::nullopt, false},
    /* This known-negative interval is separate from the protocol diagnostics.
     * Its three one-candidate fibres let the validator exercise incremental
     * progress without making every startup test computationally expensive. */
    {"progress-contract", 1U, 4U, kDiagnosticTarget, std::nullopt, false},
    /* Repeat the fixed positive after other commands have exercised backend
     * state. This catches accelerators which pass only in one internal phase
     * or fail to reinitialise correctly between independent searches. */
    {"smoke-positive-repeat", 0U, 1U, kDiagnosticTarget, kZeroKey, false},
}};

std::uint64_t find_negative_group(const cmd05::Output& target)
{
    /* Groups [0, 256) contain one key each: all mirrored byte pairs are zero
     * and the group number selects the centre byte. Check the portable
     * transform explicitly so the selected negative vector is deterministic
     * evidence rather than a probabilistic assumption about collisions. */
    for (std::uint64_t group = 0U; group < cmd05::kMiddleByteCount; ++group) {
        if (!cmd05::verifies(cmd05::key_for_ordinal(group, 0U), target)) {
            return group;
        }
    }
    throw std::runtime_error(
        "backend randomized self-test could not construct a negative vector");
}

std::string key_hex(const cmd05::Key& key)
{
    std::ostringstream text;
    text << std::hex << std::setfill('0');
    for (const std::uint8_t byte : key) {
        text << std::setw(2) << static_cast<unsigned>(byte);
    }
    return text.str();
}

[[noreturn]] void fail(std::string_view vector_name,
                       const std::string& explanation)
{
    throw std::runtime_error("backend self-test " + std::string(vector_name) +
                             " vector failed: " + explanation);
}

class VectorObservation {
public:
    explicit VectorObservation(const SelfTestVector& vector)
        : vector_(vector), expected_groups_(vector.end_group - vector.first_group)
    {
    }

    void record_candidate(const cmd05::Key& candidate)
    {
        if (!cmd05::verifies(candidate, vector_.target)) {
            fail(vector_.name, "candidate " + key_hex(candidate) +
                                   " does not produce the diagnostic target");
        }
        ++candidate_count_;
        if (vector_.expected_candidate &&
            candidate == *vector_.expected_candidate) {
            expected_candidate_seen_ = true;
        }
        const std::size_t expected_count =
            vector_.expected_candidate.has_value() ? 1U : 0U;
        if (!vector_.allow_additional_candidates &&
            candidate_count_ > expected_count) {
            fail(vector_.name,
                 "reported an extra candidate " + key_hex(candidate));
        }
    }

    void record_progress(std::uint64_t completed)
    {
        if (completed <= last_progress_ || completed > expected_groups_) {
            fail(vector_.name,
                 "reported invalid completed-fibre progress " +
                     std::to_string(completed) + " after " +
                     std::to_string(last_progress_) + "; expected a value in (" +
                     std::to_string(last_progress_) + ", " +
                     std::to_string(expected_groups_) + "]");
        }
        last_progress_ = completed;
    }

    std::size_t candidate_count() const noexcept
    {
        return candidate_count_;
    }

    bool expected_candidate_seen() const noexcept
    {
        return expected_candidate_seen_;
    }

    std::uint64_t last_progress() const noexcept
    {
        return last_progress_;
    }

private:
    const SelfTestVector& vector_;
    const std::uint64_t expected_groups_;
    bool expected_candidate_seen_ = false;
    std::size_t candidate_count_ = 0U;
    std::uint64_t last_progress_ = 0U;
};

class CandidateObserver {
public:
    explicit CandidateObserver(VectorObservation& observation)
        : observation_(observation)
    {
    }

    void operator()(const cmd05::Key& candidate) const
    {
        observation_.record_candidate(candidate);
    }

private:
    VectorObservation& observation_;
};

class ProgressObserver {
public:
    explicit ProgressObserver(VectorObservation& observation)
        : observation_(observation)
    {
    }

    void operator()(std::uint64_t completed) const
    {
        observation_.record_progress(completed);
    }

private:
    VectorObservation& observation_;
};

BackendSelfTestVectorReport run_vector(const SearchBackend& backend,
                                       const SelfTestVector& vector)
{
    const std::uint64_t expected_count =
        cmd05::candidate_count(vector.first_group, vector.end_group);
    const std::uint64_t expected_groups = vector.end_group - vector.first_group;
    VectorObservation observation(vector);
    const CandidateCallback candidate_callback = CandidateObserver(observation);
    const ProgressCallback progress_callback = ProgressObserver(observation);

    SearchResult result{};
    try {
        result = backend.search(vector.first_group, vector.end_group,
                                vector.target, candidate_callback,
                                progress_callback);
    } catch (const std::exception& error) {
        throw std::runtime_error(
            "backend self-test " + std::string(vector.name) +
            " vector search failed: " + error.what());
    }

    if (result.candidates_tested != expected_count) {
        fail(vector.name,
             "tested " + std::to_string(result.candidates_tested) +
                 " candidates; expected canonical count " +
                 std::to_string(expected_count));
    }
    if (result.candidates_found != observation.candidate_count()) {
        fail(vector.name,
             "returned candidates_found=" +
                 std::to_string(result.candidates_found) +
                 " but delivered " +
                 std::to_string(observation.candidate_count()) +
                 " candidate callback(s)");
    }
    if (observation.last_progress() != expected_groups) {
        fail(vector.name,
             "finished with completed-fibre progress " +
                 std::to_string(observation.last_progress()) + "; expected " +
                 std::to_string(expected_groups));
    }
    if (vector.expected_candidate) {
        if (!observation.expected_candidate_seen()) {
            fail(vector.name, "did not report expected candidate " +
                                  key_hex(*vector.expected_candidate));
        }
    }

    return BackendSelfTestVectorReport{
        result.candidates_tested, result.candidates_found};
}

}  // namespace

cmd05::Key make_maximum_fibre_challenge(
    const std::array<std::uint8_t, 4>& random_bytes)
{
    cmd05::Key key{};
    key[0] = random_bytes[0];
    key[1] = random_bytes[1];
    key[2] = random_bytes[2];
    key[3] = random_bytes[3];
    key[4] = static_cast<std::uint8_t>(0xFFU - random_bytes[2]);
    key[5] = static_cast<std::uint8_t>(0xFFU - random_bytes[1]);
    key[6] = static_cast<std::uint8_t>(0xFFU - random_bytes[0]);
    return key;
}

BackendSelfTestReport run_backend_self_test(
    const SearchBackend& backend)
{
    return run_backend_self_test(backend, {});
}

BackendSelfTestReport run_backend_self_test(
    const SearchBackend& backend,
    const BackendSelfTestProgressCallback& progress_callback)
{
    const BackendSelfTestVectorReport positive =
        run_vector(backend, kSelfTestVectors[0]);
    if (progress_callback) {
        progress_callback(1U, kBackendSmokeSelfTestVectorCount);
    }
    const BackendSelfTestVectorReport negative =
        run_vector(backend, kSelfTestVectors[1]);
    if (progress_callback) {
        progress_callback(2U, kBackendSmokeSelfTestVectorCount);
    }
    static_cast<void>(run_vector(backend, kSelfTestVectors[2]));
    if (progress_callback) {
        progress_callback(3U, kBackendSmokeSelfTestVectorCount);
    }
    static_cast<void>(run_vector(backend, kSelfTestVectors[3]));
    if (progress_callback) {
        progress_callback(4U, kBackendSmokeSelfTestVectorCount);
    }
    return BackendSelfTestReport{positive, negative};
}

BackendSelfTestReport run_backend_randomized_self_test(
    const SearchBackend& backend, const cmd05::Key& challenge_key)
{
    return run_backend_randomized_self_test(backend, challenge_key, {});
}

BackendSelfTestReport run_backend_randomized_self_test(
    const SearchBackend& backend, const cmd05::Key& challenge_key,
    const BackendSelfTestProgressCallback& progress_callback)
{
    const std::uint64_t positive_group =
        cmd05::encode_fibre_group(challenge_key);
    if (cmd05::fibre_size(positive_group) != cmd05::kMaximumFibreSize) {
        throw std::invalid_argument(
            "backend randomized self-test challenge does not select a "
            "maximum-size fibre");
    }
    const cmd05::Output target = cmd05::transform(challenge_key);
    const std::uint64_t negative_group = find_negative_group(target);
    const SelfTestVector positive{"random-positive", positive_group,
                                  positive_group + 1U, target, challenge_key,
                                  true};
    const SelfTestVector negative{"random-negative", negative_group,
                                  negative_group + 1U, target, std::nullopt,
                                  false};
    const BackendSelfTestVectorReport positive_report =
        run_vector(backend, positive);
    if (progress_callback) {
        progress_callback(1U, kBackendRandomizedSelfTestVectorCount);
    }
    const BackendSelfTestVectorReport negative_report =
        run_vector(backend, negative);
    if (progress_callback) {
        progress_callback(2U, kBackendRandomizedSelfTestVectorCount);
    }
    return BackendSelfTestReport{positive_report, negative_report};
}

BackendConformanceTestReport run_backend_conformance_test(
    const SearchBackend& backend, const cmd05::Key& challenge_key)
{
    return BackendConformanceTestReport{
        run_backend_self_test(backend),
        run_backend_randomized_self_test(backend, challenge_key),
    };
}

}  // namespace keysearcher
