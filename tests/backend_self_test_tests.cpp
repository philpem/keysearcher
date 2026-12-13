/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Contract tests for backend-independent startup qualification. A controllable
 * fake backend isolates evidence validation from CPU, GPU and FPGA mechanics so
 * corrupt counts, callbacks, progress and provider failures remain explicit.
 */
#include <keysearcher/backend_self_test.hpp>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

enum class Behaviour {
    success,
    count_mismatch,
    found_count_mismatch,
    missing_candidate,
    extra_candidate,
    wrong_candidate,
    provider_error,
    missing_progress,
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
        const keysearcher::ProgressCallback& progress_callback) const override
    {
        if (first_group != call_count_ || end_group != call_count_ + 1U) {
            throw std::runtime_error("test received an unexpected vector interval");
        }
        const bool positive_vector = call_count_ == 0U;
        ++call_count_;

        if (behaviour_ == Behaviour::provider_error && positive_vector) {
            throw std::runtime_error("simulated provider failure");
        }

        std::uint64_t found = 0U;
        if (positive_vector && behaviour_ != Behaviour::missing_candidate) {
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
        if (progress_callback && behaviour_ != Behaviour::missing_progress) {
            progress_callback(1U);
        }
        const std::uint64_t tested =
            behaviour_ == Behaviour::count_mismatch && positive_vector ? 0U : 1U;
        std::uint64_t reported_found = found;
        if (behaviour_ == Behaviour::found_count_mismatch && positive_vector) {
            ++reported_found;
        }
        return keysearcher::SearchResult{tested, reported_found};
    }

private:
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
        const keysearcher::ProgressCallback& progress_callback) const override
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

bool test_randomized_success()
{
    const keysearcher::cmd05::Key challenge = {
        0x12U, 0x34U, 0x56U, 0x78U, 0x9AU, 0xBCU, 0xDEU,
    };
    const RandomChallengeBackend backend(challenge);
    const keysearcher::BackendSelfTestReport report =
        keysearcher::run_backend_randomized_self_test(backend, challenge);
    const std::uint64_t expected_count = keysearcher::cmd05::fibre_size(
        keysearcher::cmd05::encode_fibre_group(challenge));
    if (report.positive.candidates_tested != expected_count ||
        report.positive.candidates_found != 1U ||
        report.negative.candidates_tested != 1U ||
        report.negative.candidates_found != 0U) {
        std::cerr << "randomized self-test returned incorrect vector evidence\n";
        return false;
    }
    return true;
}

}  // namespace

int main()
{
    if (!test_success() || !test_randomized_success() ||
        !expect_failure(Behaviour::count_mismatch, "canonical count 1") ||
        !expect_failure(Behaviour::found_count_mismatch,
                        "candidates_found=2") ||
        !expect_failure(Behaviour::missing_candidate,
                        "did not report expected candidate") ||
        !expect_failure(Behaviour::extra_candidate, "extra candidate") ||
        !expect_failure(Behaviour::wrong_candidate,
                        "does not produce the diagnostic target") ||
        !expect_failure(Behaviour::provider_error,
                        "simulated provider failure") ||
        !expect_failure(Behaviour::missing_progress,
                        "completed-fibre progress 0")) {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
