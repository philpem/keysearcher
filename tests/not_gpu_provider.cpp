/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Loadable shared library deliberately missing the GPU-provider query symbol.
 */
extern "C" int keysearcher_not_a_gpu_provider()
{
    return 1;
}
