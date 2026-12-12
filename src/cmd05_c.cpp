/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Exception-safe C ABI around the portable CMD05 reference. No C++ exception is
 * permitted to cross this boundary; callers receive a small stable status code.
 */
#include <keysearcher/cmd05_c.h>

#include <keysearcher/cmd05.hpp>

#include <algorithm>
#include <exception>
#include <iterator>
#include <stdexcept>

namespace {

keysearcher::cmd05::Key to_cpp_key(const keysearcher_cmd05_key& key)
{
    keysearcher::cmd05::Key converted{};
    std::copy(std::begin(key.bytes), std::end(key.bytes), converted.begin());
    return converted;
}

keysearcher::cmd05::Output to_cpp_output(const keysearcher_cmd05_output& output)
{
    keysearcher::cmd05::Output converted{};
    std::copy(std::begin(output.bytes), std::end(output.bytes), converted.begin());
    return converted;
}

int translate_current_exception() noexcept
{
    try {
        throw;
    } catch (const std::out_of_range&) {
        return KEYSEARCHER_STATUS_OUT_OF_RANGE;
    } catch (const std::exception&) {
        return KEYSEARCHER_STATUS_INTERNAL_ERROR;
    } catch (...) {
        return KEYSEARCHER_STATUS_INTERNAL_ERROR;
    }
}

}  // namespace

extern "C" int keysearcher_cmd05_transform(
    const keysearcher_cmd05_key *key,
    keysearcher_cmd05_output *output)
{
    if (key == nullptr || output == nullptr) {
        return KEYSEARCHER_STATUS_NULL_ARGUMENT;
    }
    try {
        const keysearcher::cmd05::Output transformed =
            keysearcher::cmd05::transform(to_cpp_key(*key));
        std::copy(transformed.begin(), transformed.end(), std::begin(output->bytes));
        return KEYSEARCHER_STATUS_OK;
    } catch (...) {
        return translate_current_exception();
    }
}

extern "C" int keysearcher_cmd05_verifies(
    const keysearcher_cmd05_key *key,
    const keysearcher_cmd05_output *target,
    int *matches)
{
    if (key == nullptr || target == nullptr || matches == nullptr) {
        return KEYSEARCHER_STATUS_NULL_ARGUMENT;
    }
    try {
        *matches = keysearcher::cmd05::verifies(
                       to_cpp_key(*key), to_cpp_output(*target))
                       ? 1
                       : 0;
        return KEYSEARCHER_STATUS_OK;
    } catch (...) {
        return translate_current_exception();
    }
}

extern "C" int keysearcher_cmd05_encode_fibre_group(
    const keysearcher_cmd05_key *key,
    std::uint64_t *group)
{
    if (key == nullptr || group == nullptr) {
        return KEYSEARCHER_STATUS_NULL_ARGUMENT;
    }
    try {
        *group = keysearcher::cmd05::encode_fibre_group(to_cpp_key(*key));
        return KEYSEARCHER_STATUS_OK;
    } catch (...) {
        return translate_current_exception();
    }
}

extern "C" int keysearcher_cmd05_fibre_size(
    std::uint64_t group,
    std::uint32_t *candidate_count)
{
    if (candidate_count == nullptr) {
        return KEYSEARCHER_STATUS_NULL_ARGUMENT;
    }
    try {
        *candidate_count = keysearcher::cmd05::fibre_size(group);
        return KEYSEARCHER_STATUS_OK;
    } catch (...) {
        return translate_current_exception();
    }
}

extern "C" int keysearcher_cmd05_candidate_prefix(
    std::uint64_t group,
    std::uint64_t *candidate_count)
{
    if (candidate_count == nullptr) {
        return KEYSEARCHER_STATUS_NULL_ARGUMENT;
    }
    try {
        *candidate_count = keysearcher::cmd05::candidate_prefix(group);
        return KEYSEARCHER_STATUS_OK;
    } catch (...) {
        return translate_current_exception();
    }
}
