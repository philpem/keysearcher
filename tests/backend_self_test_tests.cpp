/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Contract tests for backend-independent startup qualification. A controllable
 * fake backend isolates evidence validation from CPU, GPU and FPGA mechanics so
 * corrupt counts, callbacks, progress and provider failures remain explicit.
 */
#include <keysearcher/backend_self_test.hpp>

#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

enum class Behaviour {
    success,
    valid_multi_progress,
    count_mismatch,
    found_count_mismatch,
    missing_candidate,
    missing_repeated_candidate,
    extra_candidate,
    wrong_candidate,
    provider_error,
    missing_progress,
    zero_progress,
    duplicate_progress,
    regressive_progress,
    excessive_progress,
};

class VectorProgressCollector {
public:
    explicit VectorProgressCollector(
        std::vector<std::pair<unsigned, unsigned>>& progress)
        : progress_(progress)
    {
    }

    void operator()(unsigned completed, unsigned total) const
    {
        progress_.emplace_back(completed, total);
    }

private:
    std::vector<std::pair<unsigned, unsigned>>& progress_;
};

class FakeBackend final : public keysearcher::SearchBackend {
public:
    explicit FakeBackend(Behaviour behaviour) : behaviour_(behaviour) {}

    std::string_view kind() const noexcept override
    {
        return "fake";
    }

    std::string_view backend_version() const noexcept override
    {
        return "fake-v1";
    }

    std::string_view configuration_fingerprint() const noexcept override
    {
        return "fake-fingerprint";
    }

    std::uint64_t benchmark() const override
    {
        return 1U;
    }

    keysearcher::SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const keysearcher::cmd05::Output&,
        const keysearcher::CandidateCallback& candidate_callback,
        const keysearcher::ProgressCallback& progress_callback,
        const keysearcher::BatchCallback&) const override
    {
        const bool positive_vector = call_count_ == 0U;
        const bool negative_vector = call_count_ == 1U;
        const bool progress_vector = call_count_ == 2U;
        const bool repeated_positive_vector = call_count_ == 3U;
        const bool expected_interval =
            (positive_vector && first_group == 0U && end_group == 1U) ||
            (negative_vector && first_group == 1U && end_group == 2U) ||
            (progress_vector && first_group == 1U && end_group == 4U) ||
            (repeated_positive_vector && first_group == 0U && end_group == 1U);
        if (!expected_interval) {
            throw std::runtime_error("test received an unexpected vector interval");
        }
        ++call_count_;

        if (behaviour_ == Behaviour::provider_error && positive_vector) {
            throw std::runtime_error("simulated provider failure");
        }

        std::uint64_t found = 0U;
        const bool expected_positive_candidate =
            (positive_vector && behaviour_ != Behaviour::missing_candidate) ||
            (repeated_positive_vector &&
             behaviour_ != Behaviour::missing_repeated_candidate);
        if (expected_positive_candidate) {
            keysearcher::cmd05::Key candidate{};
            if (behaviour_ == Behaviour::wrong_candidate) {
                candidate.back() = 1U;
            }
            candidate_callback(candidate);
            ++found;
            if (behaviour_ == Behaviour::extra_candidate) {
                candidate_callback(candidate);
                ++found;
            }
        }
        report_progress(progress_vector, end_group - first_group,
                        progress_callback);
        const std::uint64_t tested =
            behaviour_ == Behaviour::count_mismatch && positive_vector
                ? 0U
                : keysearcher::cmd05::candidate_count(first_group, end_group);
        std::uint64_t reported_found = found;
        if (behaviour_ == Behaviour::found_count_mismatch && positive_vector) {
            ++reported_found;
        }
        return keysearcher::SearchResult{tested, reported_found};
    }

private:
    void report_progress(
        bool progress_vector, std::uint64_t expected_groups,
        const keysearcher::ProgressCallback& progress_callback) const
    {
        if (!progress_callback ||
            (behaviour_ == Behaviour::missing_progress && !progress_vector)) {
            return;
        }
        if (!progress_vector) {
            progress_callback(1U);
            return;
        }

        switch (behaviour_) {
        case Behaviour::valid_multi_progress:
            progress_callback(1U);
            progress_callback(2U);
            progress_callback(3U);
            return;
        case Behaviour::zero_progress:
            progress_callback(0U);
            return;
        case Behaviour::duplicate_progress:
            progress_callback(1U);
            progress_callback(1U);
            return;
        case Behaviour::regressive_progress:
            progress_callback(2U);
            progress_callback(1U);
            return;
        case Behaviour::excessive_progress:
            progress_callback(expected_groups + 1U);
            return;
        default:
            progress_callback(expected_groups);
            return;
        }
    }

    Behaviour behaviour_;
    mutable std::uint64_t call_count_ = 0U;
};

class RandomChallengeBackend final : public keysearcher::SearchBackend {
public:
    explicit RandomChallengeBackend(keysearcher::cmd05::Key expected_key)
        : expected_key_(expected_key),
          expected_group_(keysearcher::cmd05::encode_fibre_group(expected_key)),
          expected_target_(keysearcher::cmd05::transform(expected_key))
    {
    }

    std::string_view kind() const noexcept override { return "fake"; }
    std::string_view backend_version() const noexcept override
    {
        return "fake-v1";
    }
    std::string_view configuration_fingerprint() const noexcept override
    {
        return "fake-fingerprint";
    }
    std::uint64_t benchmark() const override { return 1U; }

    keysearcher::SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const keysearcher::cmd05::Output& target,
        const keysearcher::CandidateCallback& candidate_callback,
        const keysearcher::ProgressCallback& progress_callback,
        const keysearcher::BatchCallback&) const override
    {
        if (end_group != first_group + 1U || target != expected_target_) {
            throw std::runtime_error(
                "randomized test received an invalid vector");
        }
        std::uint64_t found = 0U;
        if (first_group == expected_group_) {
            candidate_callback(expected_key_);
            found = 1U;
        } else if (keysearcher::cmd05::verifies(
                       keysearcher::cmd05::key_for_ordinal(first_group, 0U),
                       target)) {
            throw std::runtime_error(
                "negative vector was not guaranteed negative");
        }
        progress_callback(1U);
        return keysearcher::SearchResult{
            keysearcher::cmd05::fibre_size(first_group), found};
    }

private:
    keysearcher::cmd05::Key expected_key_;
    std::uint64_t expected_group_;
    keysearcher::cmd05::Output expected_target_;
};

class ConformanceBackend final : public keysearcher::SearchBackend {
public:
    explicit ConformanceBackend(keysearcher::cmd05::Key expected_key)
        : expected_key_(expected_key),
          expected_group_(keysearcher::cmd05::encode_fibre_group(expected_key)),
          expected_target_(keysearcher::cmd05::transform(expected_key))
    {
    }

    std::string_view kind() const noexcept override { return "fake"; }
    std::string_view backend_version() const noexcept override
    {
        return "fake-v1";
    }
    std::string_view configuration_fingerprint() const noexcept override
    {
        return "fake-fingerprint";
    }
    std::uint64_t benchmark() const override { return 1U; }

    keysearcher::SearchResult search(
        std::uint64_t first_group, std::uint64_t end_group,
        const keysearcher::cmd05::Output& target,
        const keysearcher::CandidateCallback& candidate_callback,
        const keysearcher::ProgressCallback& progress_callback,
        const keysearcher::BatchCallback&) const override
    {
        if (call_count_ == 0U && (first_group != 0U || end_group != 1U)) {
            throw std::runtime_error("invalid conformance smoke-positive vector");
        }
        if (call_count_ == 1U && (first_group != 1U || end_group != 2U)) {
            throw std::runtime_error("invalid conformance smoke-negative vector");
        }
        if (call_count_ == 2U && (first_group != 1U || end_group != 4U)) {
            throw std::runtime_error("invalid conformance progress vector");
        }
        if (call_count_ == 3U && (first_group != 0U || end_group != 1U)) {
            throw std::runtime_error(
                "invalid conformance repeated smoke-positive vector");
        }
        if (call_count_ == 4U &&
            (first_group != expected_group_ || end_group != expected_group_ + 1U ||
             target != expected_target_)) {
            throw std::runtime_error("invalid conformance maximum-fibre vector");
        }
        if (call_count_ == 5U &&
            (end_group != first_group + 1U || target != expected_target_ ||
             first_group == expected_group_)) {
            throw std::runtime_error("invalid conformance negative vector");
        }

        std::uint64_t found = 0U;
        if (call_count_ == 0U || call_count_ == 3U) {
            candidate_callback(keysearcher::cmd05::Key{});
            found = 1U;
        } else if (call_count_ == 4U) {
            candidate_callback(expected_key_);
            found = 1U;
        }
        progress_callback(end_group - first_group);
        ++call_count_;
        return keysearcher::SearchResult{
            keysearcher::cmd05::candidate_count(first_group, end_group), found};
    }

private:
    keysearcher::cmd05::Key expected_key_;
    std::uint64_t expected_group_;
    keysearcher::cmd05::Output expected_target_;
    mutable std::uint64_t call_count_ = 0U;
};

bool expect_failure(Behaviour behaviour, std::string_view expected_message)
{
    try {
        const FakeBackend backend(behaviour);
        static_cast<void>(keysearcher::run_backend_self_test(backend));
    } catch (const std::runtime_error& error) {
        if (std::string_view(error.what()).find(expected_message) !=
            std::string_view::npos) {
            return true;
        }
        std::cerr << "self-test failure did not contain '" << expected_message
                  << "': " << error.what() << '\n';
        return false;
    }
    std::cerr << "self-test unexpectedly passed; expected '" << expected_message
              << "'\n";
    return false;
}

bool test_success()
{
    const FakeBackend backend(Behaviour::success);
    const keysearcher::BackendSelfTestReport report =
        keysearcher::run_backend_self_test(backend);
    if (report.positive.candidates_tested != 1U ||
        report.positive.candidates_found != 1U ||
        report.negative.candidates_tested != 1U ||
        report.negative.candidates_found != 0U) {
        std::cerr << "successful self-test returned incorrect vector evidence\n";
        return false;
    }
    return true;
}

bool test_valid_multi_progress()
{
    const FakeBackend backend(Behaviour::valid_multi_progress);
    static_cast<void>(keysearcher::run_backend_self_test(backend));
    return true;
}

bool test_reports_vector_progress()
{
    std::vector<std::pair<unsigned, unsigned>> progress;
    const FakeBackend backend(Behaviour::success);
    static_cast<void>(keysearcher::run_backend_self_test(
        backend, VectorProgressCollector(progress)));
    const std::vector<std::pair<unsigned, unsigned>> expected = {
        {1U, 4U}, {2U, 4U}, {3U, 4U}, {4U, 4U}};
    if (progress != expected) {
        std::cerr << "self-test did not report vector completion progress\n";
        return false;
    }
    return true;
}

bool test_randomized_success()
{
    const std::array<std::uint8_t, 4> random_bytes = {
        0x12U, 0x34U, 0x56U, 0x78U};
    const keysearcher::cmd05::Key challenge =
        keysearcher::make_maximum_fibre_challenge(random_bytes);
    const RandomChallengeBackend backend(challenge);
    std::vector<std::pair<unsigned, unsigned>> progress;
    const keysearcher::BackendSelfTestReport report =
        keysearcher::run_backend_randomized_self_test(
            backend, challenge, VectorProgressCollector(progress));
    const std::uint64_t expected_count = keysearcher::cmd05::fibre_size(
        keysearcher::cmd05::encode_fibre_group(challenge));
    if (report.positive.candidates_tested != expected_count ||
        report.positive.candidates_found != 1U ||
        report.negative.candidates_tested != 1U ||
        report.negative.candidates_found != 0U) {
        std::cerr << "randomized self-test returned incorrect vector evidence\n";
        return false;
    }
    const std::vector<std::pair<unsigned, unsigned>> expected_progress = {
        {1U, 2U}, {2U, 2U}};
    if (progress != expected_progress) {
        std::cerr << "randomized self-test did not report vector progress\n";
        return false;
    }
    return true;
}

bool test_conformance_success()
{
    const std::array<std::uint8_t, 4> random_bytes = {
        0x12U, 0x34U, 0x56U, 0x78U};
    const keysearcher::cmd05::Key challenge =
        keysearcher::make_maximum_fibre_challenge(random_bytes);
    if (keysearcher::cmd05::fibre_size(
            keysearcher::cmd05::encode_fibre_group(challenge)) !=
        keysearcher::cmd05::kMaximumFibreSize) {
        std::cerr << "maximum-fibre challenge helper returned the wrong shape\n";
        return false;
    }

    const ConformanceBackend backend(challenge);
    const keysearcher::BackendConformanceTestReport report =
        keysearcher::run_backend_conformance_test(backend, challenge);
    if (report.smoke.positive.candidates_tested != 1U ||
        report.maximum_fibre.positive.candidates_tested !=
            keysearcher::cmd05::kMaximumFibreSize ||
        report.maximum_fibre.positive.candidates_found != 1U ||
        report.maximum_fibre.negative.candidates_tested != 1U) {
        std::cerr << "conformance test returned incorrect vector evidence\n";
        return false;
    }
    return true;
}

bool test_randomized_rejects_nonmaximum_fibre()
{
    const keysearcher::cmd05::Key challenge{};
    const RandomChallengeBackend backend(challenge);
    try {
        static_cast<void>(
            keysearcher::run_backend_randomized_self_test(backend, challenge));
    } catch (const std::invalid_argument& error) {
        if (std::string_view(error.what()).find("maximum-size fibre") !=
            std::string_view::npos) {
            return true;
        }
        std::cerr << "maximum-fibre rejection had unexpected diagnostic: "
                  << error.what() << '\n';
        return false;
    }
    std::cerr << "randomized self-test accepted a nonmaximum fibre\n";
    return false;
}

}  // namespace

int main()
{
    if (!test_success() || !test_valid_multi_progress() ||
        !test_reports_vector_progress() ||
        !test_randomized_success() || !test_conformance_success() ||
        !test_randomized_rejects_nonmaximum_fibre() ||
        !expect_failure(Behaviour::count_mismatch, "canonical count 1") ||
        !expect_failure(Behaviour::found_count_mismatch,
                        "candidates_found=2") ||
        !expect_failure(Behaviour::missing_candidate,
                        "did not report expected candidate") ||
        !expect_failure(Behaviour::missing_repeated_candidate,
                        "smoke-positive-repeat vector failed") ||
        !expect_failure(Behaviour::extra_candidate, "extra candidate") ||
        !expect_failure(Behaviour::wrong_candidate,
                        "does not produce the diagnostic target") ||
        !expect_failure(Behaviour::provider_error,
                        "simulated provider failure") ||
        !expect_failure(Behaviour::missing_progress,
                        "completed-fibre progress 0") ||
        !expect_failure(Behaviour::zero_progress,
                        "progress 0 after 0; expected a value in (0, 3]") ||
        !expect_failure(Behaviour::duplicate_progress,
                        "progress 1 after 1; expected a value in (1, 3]") ||
        !expect_failure(Behaviour::regressive_progress,
                        "progress 1 after 2; expected a value in (2, 3]") ||
        !expect_failure(Behaviour::excessive_progress,
                        "progress 4 after 0; expected a value in (0, 3]")) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
