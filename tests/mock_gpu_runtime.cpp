/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Tiny package-private dependency for the dynamic-provider loader test. The
 * provider calls this symbol during ABI negotiation, proving that its
 * $ORIGIN/mock-runtime RUNPATH remains usable through the production loader.
 */

extern "C" int keysearcher_mock_runtime_marker()
{
    return 0x4B53;
}
