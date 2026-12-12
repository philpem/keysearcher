/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Internal portable model of the recovered ACM/SEC nonlinear function (NLF).
 * The implementation is derived from hacktv/src/eurocypher.c commit 8784354.
 */
#ifndef KEYSEARCHER_NLF_HPP
#define KEYSEARCHER_NLF_HPP

#include <array>
#include <cstdint>

namespace keysearcher::cmd05::detail {

// Load one round input, execute the byte-interface clock count selected by mode,
// and return the assembled NLF byte. State does not carry between round calls.
std::uint8_t run_nlf(const std::array<std::uint8_t, 8>& input,
                     std::uint8_t mode);

}  // namespace keysearcher::cmd05::detail

#endif
