/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Generic backend self-test implementation. Immutable one-candidate fibres
 * keep startup cost negligible while exercising runtime target handling, both
 * match outcomes, callbacks, exact canonical accounting and completed-fibre
 * progress through the production SearchBackend boundary.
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
    std::optional<cmd05::Key> expected_candidate;
};

/* These are the control-plane protocol-v2 diagnostics. Keep the target and
 * intervals literal so a defect in the portable transform cannot silently
 * redefine the test presented to an optimized backend. */
constexpr cmd05::Output kDiagnosticTarget = {
    0xEEU, 0xF6U, 0xB0U, 0x57U, 0xF9U, 0x2CU, 0x76U, 0x92U,
};
constexpr cmd05::Key kZeroKey{};
constexpr std::array<SelfTestVector, 2> kSelfTestVectors = {{
    {"positive", 0U, 1U, kZeroKey},
    {"negative", 1U, 2U, std::nullopt},
}};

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
        if (!cmd05::verifies(candidate, kDiagnosticTarget)) {
            fail(vector_.name, "candidate " + key_hex(candidate) +
                                   " does not produce the diagnostic target");
        }
        const std::size_t expected_size =
            vector_.expected_candidate.has_value() ? 1U : 0U;
        ++candidate_count_;
        if (candidate_count_ > expected_size) {
            fail(vector_.name,
                 "reported an extra candidate " + key_hex(candidate));
        }
        first_candidate_ = candidate;
    }

    void record_progress(std::uint64_t completed)
    {
        if (completed <= last_progress_ || completed > expected_groups_) {
            fail(vector_.name,
                 "reported invalid completed-fibre progress " +
                     std::to_string(completed) + " after " +
                     std::to_string(last_progress_));
        }
        last_progress_ = completed;
    }

    std::size_t candidate_count() const noexcept
    {
        return candidate_count_;
    }

    const std::optional<cmd05::Key>& first_candidate() const noexcept
    {
        return first_candidate_;
    }

    std::uint64_t last_progress() const noexcept
    {
        return last_progress_;
    }

private:
    const SelfTestVector& vector_;
    const std::uint64_t expected_groups_;
    std::optional<cmd05::Key> first_candidate_;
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
                                kDiagnosticTarget, candidate_callback,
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
        if (!observation.first_candidate()) {
            fail(vector.name, "did not report expected candidate " +
                                  key_hex(*vector.expected_candidate));
        }
        if (*observation.first_candidate() != *vector.expected_candidate) {
            fail(vector.name,
                 "reported candidate " +
                     key_hex(*observation.first_candidate()) +
                     "; expected " + key_hex(*vector.expected_candidate));
        }
    } else if (observation.first_candidate()) {
        fail(vector.name,
             "reported unexpected candidate " +
                 key_hex(*observation.first_candidate()));
    }

    return BackendSelfTestVectorReport{
        result.candidates_tested, result.candidates_found};
}

}  // namespace

BackendSelfTestReport run_backend_self_test(const SearchBackend& backend)
{
    return BackendSelfTestReport{
        run_vector(backend, kSelfTestVectors[0]),
        run_vector(backend, kSelfTestVectors[1]),
    };
}

}  // namespace keysearcher
