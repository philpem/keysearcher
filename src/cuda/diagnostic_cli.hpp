/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * Internal entry point for the standalone CUDA diagnostics. The implementation
 * lives with the CUDA engine because the diagnostics exercise its private
 * kernels and keyspace representations directly. Keeping main() separate lets
 * the worker library and diagnostic executable share the same implementation.
 */
#ifndef KEYSEARCHER_CUDA_FIBRE_CLI_HPP
#define KEYSEARCHER_CUDA_FIBRE_CLI_HPP

namespace keysearcher {

int run_cuda_fibre_cli(int argc, char** argv);

}  // namespace keysearcher

#endif
