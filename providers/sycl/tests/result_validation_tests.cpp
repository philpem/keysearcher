/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Device match records are deliberately treated as untrusted input. Tests
 * cover canonical reconstruction, duplicate rejection, interval bounds and
 * independent reference verification before callbacks can observe a key.
 */
#include "result_validation.hpp"

#include <keysearcher/cmd05.hpp>

#include <algorithm>
#include <exception>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

keysearcher::gpu::FibreMatch make_match(const keysearcher::cmd05::Key& key)
{
    keysearcher::gpu::FibreMatch match{};
    match.group = keysearcher::cmd05::encode_fibre_group(key);
    match.candidate = keysearcher::cmd05::ordinal_for_key(key);
    std::copy(key.begin(), key.end(), match.key);
    return match;
}

bool rejects(std::vector<keysearcher::gpu::FibreMatch> matches,
             std::uint64_t first_group, std::uint64_t end_group,
             const keysearcher::cmd05::Output& target,
             std::string_view description)
{
    try {
        static_cast<void>(keysearcher::sycl_provider::validate_matches(
            std::move(matches), first_group, end_group, target));
    } catch (const std::exception&) {
        return true;
    }
    std::cerr << "match validation accepted " << description << '\n';
    return false;
}

}  // namespace

int main()
{
    keysearcher::cmd05::Key key{};
    key[0] = 0x12U;
    key[1] = 0x34U;
    key[2] = 0x56U;
    key[3] = 0x78U;
    key[4] = 0x9AU;
    key[5] = 0xBCU;
    key[6] = 0xDEU;
    const keysearcher::cmd05::Output target =
        keysearcher::cmd05::transform(key);
    const keysearcher::gpu::FibreMatch match = make_match(key);
    const std::vector<keysearcher::cmd05::Key> valid =
        keysearcher::sycl_provider::validate_matches(
            {match}, match.group, match.group + 1U, target);
    if (valid.size() != 1U || valid.front() != key) {
        std::cerr << "valid device match did not survive host validation\n";
        return 1;
    }

    keysearcher::gpu::FibreMatch malformed = match;
    malformed.key[0] ^= 1U;
    keysearcher::cmd05::Output wrong_target = target;
    wrong_target[0] ^= 1U;
    if (!rejects({match, match}, match.group, match.group + 1U, target,
                 "a duplicate") ||
        !rejects({match}, match.group + 1U, match.group + 2U, target,
                 "an out-of-range group") ||
        !rejects({malformed}, match.group, match.group + 1U, target,
                 "a malformed key") ||
        !rejects({match}, match.group, match.group + 1U, wrong_target,
                 "a false candidate")) {
        return 1;
    }
    return 0;
}
