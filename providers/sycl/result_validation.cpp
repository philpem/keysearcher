/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
#include "result_validation.hpp"

#include <algorithm>
#include <stdexcept>

namespace keysearcher::sycl_provider {
namespace {

bool before(const gpu::FibreMatch& left, const gpu::FibreMatch& right)
{
    return left.group < right.group ||
           (left.group == right.group && left.candidate < right.candidate);
}

bool same_position(const gpu::FibreMatch& left, const gpu::FibreMatch& right)
{
    return left.group == right.group && left.candidate == right.candidate;
}

}  // namespace

std::vector<cmd05::Key> validate_matches(
    std::vector<gpu::FibreMatch> matches,
    std::uint64_t first_group, std::uint64_t end_group,
    const cmd05::Output& target)
{
    std::sort(matches.begin(), matches.end(), before);
    std::vector<cmd05::Key> validated;
    validated.reserve(matches.size());
    for (std::size_t index = 0U; index < matches.size(); ++index) {
        const gpu::FibreMatch& match = matches[index];
        if (match.group < first_group || match.group >= end_group) {
            throw std::runtime_error("SYCL device returned a match outside the requested interval");
        }
        if (index != 0U && same_position(matches[index - 1U], match)) {
            throw std::runtime_error("SYCL device returned a duplicate match");
        }
        const cmd05::Key key = cmd05::key_for_ordinal(match.group,
                                                       match.candidate);
        if (!std::equal(key.begin(), key.end(), match.key)) {
            throw std::runtime_error("SYCL device match key disagrees with canonical reconstruction");
        }
        if (!cmd05::verifies(key, target)) {
            throw std::runtime_error("SYCL device returned a candidate rejected by the reference verifier");
        }
        validated.push_back(key);
    }
    return validated;
}

}  // namespace keysearcher::sycl_provider
