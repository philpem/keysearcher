/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Process boundary for the standalone CUDA diagnostic tool. The engine owns
 * command parsing and diagnostics that require its private kernels; this file
 * only translates an uncaught engine failure into a stable process result.
 */
#include "cuda_fibre_cli.hpp"

#include <cstdio>
#include <exception>

int main(int argc, char** argv)
{
    try {
        return keysearcher::run_cuda_fibre_cli(argc, argv);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "keysearcher_cuda_fibre: %s\n", error.what());
        return 1;
    }
}
