Keysearcher macOS ARM64 test build
==================================

This archive is an ad-hoc-signed, non-notarized command-line test build for
Apple Silicon Macs running macOS 13 or newer. It does not require a Developer
ID certificate. The Metal library is embedded in both executables.

Check the packaged files before running them:

    shasum -a 256 -c SHA256SUMS
    codesign --verify --strict keysearcher_worker
    codesign --verify --strict keysearcher_metal_kernel_tests

List the worker's CPU and Metal devices:

    ./keysearcher_worker --list-devices

Run the physical Metal positive/negative differential smoke test:

    ./keysearcher_metal_kernel_tests

Exit status 0 means all four Metal vectors matched the portable CMD05
reference. Exit status 77 means no usable Metal device was available and is
not qualification evidence. Any other non-zero status is a test failure.

Capture a short optimization benchmark after the smoke test passes:

    ./keysearcher_worker --gpu-benchmark metal-benchmark.log

This uses one warmup and five measured samples. It deliberately skips the
correctness vectors, so the resulting log is timing evidence only and must not
be used to qualify a backend or release. The log compares the production
kernel with Metal work-group, pipeline-bound, batch-size and constant-buffer
experiments. It also isolates compact round state and WG128 row-major
threadgroup key planes; campaign searches never select those experimental
variants.

For a retention decision, repeat the comparison with correctness
qualification and the full balanced sample count:

    ./keysearcher_worker --gpu-performance-log metal-qualified.log

If Gatekeeper quarantines this non-notarized test build, first verify the
archive checksum published beside the artifact. You can then approve the
binary in System Settings > Privacy & Security, or remove quarantine from this
extracted directory with:

    xattr -dr com.apple.quarantine .

DEPENDENCIES.txt records the Mach-O runtime dependencies inspected by CI. The
build uses only macOS system libraries; Homebrew is not required at runtime.
