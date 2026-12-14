/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Host validation of untrusted device match records. The accelerator is an
 * optimization only: canonical key reconstruction and the portable reference
 * transform decide which candidates may cross the provider ABI.
 */
#pragma once

#include "../../src/gpu/fibre_work.hpp"

#include <keysearcher/cmd05.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace keysearcher::sycl_provider {

std::vector<cmd05::Key> reconstruct_sorted_matches(
    std::vector<gpu::FibreMatch> matches,
    std::uint64_t first_group, std::uint64_t end_group);

std::vector<cmd05::Key> validate_matches(
    std::vector<gpu::FibreMatch> matches,
    std::uint64_t first_group, std::uint64_t end_group,
    const cmd05::Output& target);

}  // namespace keysearcher::sycl_provider
