# Intel GPU provider implementation design

## Status and scope

This document defines the first production implementation of the Intel GPU
provider. The implementation is now present under `providers/sycl` and the
pinned IntelLLVM 2026.2.1 container compiles its real device kernel. CI also
executes the production shared-local-memory layout and work-group geometry
through the pinned oneAPI CPU OpenCL runtime using small positive and negative
fibre searches. The CPU compiler rejects Intel's GPU-only automatic-GRF option,
so that property is compile-checked but not executed in the portable smoke
test. For beta field testing, the production kernel uses plane-major shared
local memory (SLM), a 64-work-item group and Intel's per-kernel automatic
general register file (GRF) selection. The former private-memory kernel and
compiler-default-GRF
alternatives remain in the offline performance matrix. The development host
still has no Intel GPU, so this default's Level Zero execution remains
**hardware qualification pending**.

The provider is a dynamically loaded Linux shared library. It:

- discover Intel GPU root devices through the SYCL Level Zero backend;
- give each physical device an identity derived from its Level Zero UUID;
- search complete canonical CMD05 fibre intervals for a runtime target;
- report every matching key and only checkpoint complete fibres;
- treat an absent runtime, driver, or supported device as a normal empty
  discovery result; and
- require no `LD_LIBRARY_PATH`, `LD_PRELOAD`, or vendor environment variable.

The implementation is a separate release component rather than part of the
core CPU, FPGA, and NVIDIA ELF. It depends on the generic provider loader and a
provider-neutral executor registry described below. The C ABI in
`include/keysearcher/gpu_provider.h` remains the boundary between the worker and
vendor code.

## Responsibilities and trust boundary

The provider owns all SYCL objects, queues, device allocations, asynchronous
exceptions, and kernel launches. Those objects must not cross the provider ABI.
The worker owns the request, callback, result, and diagnostic buffers. The
generic host adapter owns the loaded-library lifetime for at least as long as
any provider device handle.

The provider is an optimization, not a source of trusted evidence. Every key it
reports is checked with `cmd05::verifies` in the host adapter before it is sent
to the control plane. Candidate-count evidence is derived independently with
`cmd05::candidate_count`; the worker rejects a successful provider result whose
`candidates_tested` differs. The server's startup diagnostics, initial duplicate
work units, and continuing audits remain authoritative.

Provider errors are local executor failures. A failed Intel device must not stop
CPU, FPGA, NVIDIA, AMD, or another Intel executor. Explicit device selection or
`--require-gpu` changes an unavailable device into a clear startup error.

## Prerequisite host changes

The generic dynamic-loader change should land first. It returns a provider
instance containing the validated ABI table and a shared library-lifetime token;
the token must be retained by every `ProviderBackend` created from that table.
Search paths are application-owned and trusted, and a missing optional library
is non-fatal. Loading arbitrary libraries from the current directory or an
environment-provided path is not acceptable.

The existing `BackendKind` enum is also too narrow: it treats CUDA as both an
executor category and a provider identity. Replace the GPU-specific enum cases
in executor configuration with a structural GPU executor carrying:

```text
executor category: gpu
provider name:      sycl
provider instance:  loaded ABI table and lifetime token
provider device:    provider-local index selected by stable ID
```

`SearchBackend::kind()` remains the server-visible algorithm family (`cuda`,
`hip`, or `sycl`). Automatic discovery iterates the loaded provider registry,
then resolves requested stable IDs across that registry. The legacy
`--backend cuda` spelling remains compatibility policy in the command parser;
it must not be the internal representation used for every GPU provider.

This registry refactor should be one shared change, not repeated in the Intel
and AMD provider branches.

## Device discovery and stable identity

The library initializes SYCL lazily when `enumerate_device` is first called.
It selects platforms whose backend is
`sycl::backend::ext_oneapi_level_zero`, enumerates only the root devices returned
by those platforms, and retains devices satisfying all of these conditions:

- `device.is_gpu()` is true;
- the vendor ID is Intel's PCI vendor ID `0x8086`;
- the underlying Level Zero handle returns a valid 16-byte device UUID from
  `zeDeviceGetProperties`.

Enumeration order is never persistent identity. The ABI stable ID is:

```text
sycl-<32 lowercase hexadecimal Level Zero UUID digits>
```

For example, a UUID beginning `00112233-4455-6677-8899-aabbccddeeff`
produces `sycl-00112233445566778899aabbccddeeff`. The 37-byte result fits the
ABI's 64-byte field and the worker's stable-ID character restrictions. A device
without a usable UUID makes Intel discovery fail with a diagnostic rather than
receive an ordinal or PCI-address identity that could change after reboot. The
provider ABI has no per-device warning channel, so silently omitting such a
device would make an explicitly requested device impossible to diagnose.

Only root devices are exposed initially. Partitioning one physical GPU into
sub-devices would otherwise create duplicate executors contending for the same
hardware. If explicit partition support is added later, the Level Zero
sub-device UUID becomes its stable ID and the scheduling policy must ensure that
the root device and its children cannot be selected together.

`provider_device_index` is an index into the provider's immutable discovery
snapshot for the current process. `create_device` rechecks the chosen device's
UUID before returning a handle, so an invalid or stale index fails rather than
opening a different GPU.

The Level Zero specification exposes UUIDs through `ze_device_properties_t` and
`zeDeviceGetProperties`; SYCL obtains the native Level Zero device handle with
`get_native<sycl::backend::ext_oneapi_level_zero>`. See the
[Level Zero device API](https://oneapi-src.github.io/level-zero-spec/level-zero/1.20.41/core/api/apis/device.html)
and the [Intel SYCL Level Zero backend specification](https://www.intel.com/content/www/us/en/docs/dpcpp-cpp-compiler/developer-guide-reference/2026-0/intel-oneapi-level-zero-backend-specification.html).

## Search engine

### Canonical input

`search` validates the ABI structure sizes, callback requirements, target, and
half-open interval before touching the device. It rejects reversed intervals or
an endpoint above `cmd05::kCanonicalGroupCount`. Empty intervals succeed with
zero counts and no progress callback.

The engine consumes the provider-neutral bounded fibre work records from
`src/gpu`:
group number, first ordinal, ordinal count, pair choices, centre byte, and the
round-23 output shared by the fibre. The host creates records using the
canonical functions in `cmd05.cpp`; the provider must not introduce another
mixed-radix mapping. A record never spans a fibre boundary.

### Kernel

The kernel instantiates the shared 32-candidate word-bitsliced core with a
SYCL-compatible ternary Boolean primitive. It is not a separate port, a scalar
CMD05 implementation or a host-expanded list of seven-byte keys. Each work-item:

1. reconstructs as many as 32 canonical keys from a fibre record;
2. transposes their 56 key bits into 32-bit planes;
3. starts from the shared state after round 23;
4. evaluates rounds 22 through 8 for all active candidates;
5. compares each output byte while evaluating rounds 7 through 0, eliminating
   non-matching candidates as soon as the byte is final; and
6. atomically appends every surviving group/ordinal pair to a bounded result
   buffer.

The production beta stores its 56 key planes in plane-major SLM shared by a
64-work-item group. Its operation object requests Intel's automatic GRF size as
a per-kernel property, allowing the compiler to choose the supported register
allocation for each target without a global environment variable. This can
reduce spills at the cost of fewer resident hardware threads, so it is a beta
policy to gather physical Arc evidence rather than a universal performance
claim. The performance sidecar retains the private WG128 kernel with both the
compiler-default and automatic GRF policies, plus compiler-default-GRF SLM
kernels at work-group sizes 64, 128 and 256.

The SYCL primitive must initially use ordinary portable integer operations.
NVIDIA `lop3.b32`, CUDA launch bounds and CUDA shared-memory declarations remain
in `src/cuda`; SYCL queue, local-memory and launch details remain in the SYCL
provider. Algebraic Intel-specific changes are a later measured optimization,
after equivalence is established.

The match buffer is deliberately bounded. Exhaustion fails the entire batch;
it must never return a successful partial result. On success the host rebuilds
each key from its group and ordinal, verifies it with the scalar reference, and
only then invokes the candidate callback. Duplicate or out-of-range match
records are provider errors. Match records are sorted by group and ordinal so
callback order is deterministic.

### Batching, completion, and errors

A launch contains whole fibres whenever memory permits. A very large fibre may
be split into ordinal records, but progress is published only after all records
for that fibre have completed, their result buffers have been copied, and all
matches have passed reference verification. Restart may repeat the current
fibre; it can never checkpoint past unfinished work.

The provider uses an in-order SYCL queue for the initial implementation. Every
submission is followed through its event, and asynchronous exceptions are
captured into provider-owned state before returning across the C ABI. A failed
allocation, launch, copy, synchronization, or callback reports the failed
operation and stable device ID in the bounded error buffer. No C++ exception
crosses the ABI.

`candidates_tested` is accumulated from successful canonical work records, then
checked against `cmd05::candidate_count(first_group, end_group)`. A provider
cannot claim completion from the number of work-items launched, because the
last bit-plane can contain inactive lanes.

## Provider metadata

The ABI values are:

```text
provider_name:    sycl
provider_version: sycl-bitslice-v1
```

The configuration fingerprint is a bounded, deterministic string containing:

```text
sycl-bitslice-v1;ze=<driver-version>;class=<vendor-id>:<device-id>;wg=<work-group-size>;kernel=<kernel-variant>
```

It includes only non-unique settings that can affect kernel correctness. The
numeric Level Zero vendor and device IDs identify a product class rather than a
physical adapter. The opaque human-readable device name is not used because a
runtime is not required to keep that string free of serial-like suffixes. The
fingerprint also excludes the physical device UUID, PCI address, enumeration
ordinal, benchmark result and transient memory size. The local UUID remains
available only for stable device selection. The server-visible values are
encoded in a versioned SHA-256 digest because the ABI's current 64-byte
fingerprint field cannot hold the raw class data. Hashing a UUID would not
anonymize it and is prohibited. Changing kernel arithmetic or launch geometry
requires a new algorithm version or fingerprint and therefore fresh server
diagnostics.

## Offline self-test and pre-registration gate

One provider-neutral self-test command is required for Intel and AMD
qualification. It is implemented above the provider ABI, not in this library,
and prints provider name/version, stable device ID, display name, configuration
fingerprint, exact candidate counts, and pass/fail status. Its smoke stage uses
the immutable server diagnostic-v2 vectors unchanged:

```text
target:                 eef6b057f92c7692
positive interval:      [0, 1)
positive expected key:  00000000000000
negative interval:      [1, 2)
candidate count:         1 for each interval
```

Both searches must report the reference `cmd05::candidate_count` for their
interval. The positive search must report exactly the expected key, and the
negative search must report no key. The host independently verifies candidate
bytes. Any provider error, count mismatch, missing/extra key, or fingerprint
failure fails the command.

The common smoke stage also searches a three-fibre interval and requires
strictly increasing progress ending at the exact interval boundary. It then
repeats the fixed positive vector to detect state retained between searches.

The maximum-fibre conformance stage then generates four ephemeral random bytes
and derives a key in a maximum-size fibre by making each mirrored byte pair sum
to 255. It searches all 16,777,216 candidates for the portable reference output.
A second, one-candidate fibre is selected only after the reference confirms
that it cannot match the same output. The random key is neither printed nor
sent to the control plane. This guarantees that bounded accelerator launches,
ordinary fibre enumeration and runtime target handling are exercised in
addition to the cheap fixed smoke vectors.

The worker automatically runs both stages for every selected GPU before
registration. A changed node-visible client version or configuration
fingerprint will still cause server diagnostics. Passing the local test proves
only that a device/kernel path can execute these vectors; it does not establish
node reputation, replace the server's first three canonical duplicate work
units, or reduce subsequent audit policy.

## Build and packaging

The provider is opt-in and built with the pinned Intel oneAPI DPC++ toolchain.
The CMake surface is:

```sh
cmake -S providers/sycl -B build-sycl \
  -DCMAKE_CXX_COMPILER=icpx \
  -DKEYSEARCHER_SOURCE_DIR="$PWD"
cmake --build build-sycl --config Release
```

It produces `libkeysearcher_gpu_sycl.so` with hidden visibility except for
`keysearcher_gpu_provider_query`. The provider links to the packaged SYCL
runtime and to the build-time Level Zero loader ABI. The AppImage leaves the
loader itself on the host beside its hardware-matched Intel GPU driver. The
provider must not be linked into the core ELF, and the ordinary build must not
require oneAPI headers or libraries.

CI builds a focused compiler image from these pinned inputs:

```text
ubuntu:24.04
sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
intel-oneapi-dpcpp-cpp-2026.2=2026.2.1-990
```

The builder definition is `providers/sycl/ci/Dockerfile`. It verifies the
checksum and fingerprint of Intel's repository signing-key bundle before
installing the exact compiler version. Intel's complete toolkit image expands
to more than 10 GB and includes unrelated profilers and numerical libraries;
it exceeded the disk available on a hosted runner. The focused builder is
about 3.7 GB and retains the same IntelLLVM 2026.2.1 compiler while omitting
those unrelated components. The workflow rejects a builder of 5 GB or more so
accidental dependency growth is visible before the hosted runner again becomes
unreliable.

The compile-tested provider currently needs `libsycl.so.9`, Intel compiler
support libraries, `libze_loader.so.1` and the usual GNU/Linux C++ runtime. The
beta MultiGPU AppImage collects the provider-specific part in the pinned oneAPI
builder and relocates it below the provider's `$ORIGIN/intel` RUNPATH. The
Level Zero loader and general system libraries resolve from the host. Packaged
Intel and third-party licensing files retain exact checksums.

Compile CI runs inside that focused builder. Base-image digest, Intel signing
key and compiler-package changes are reviewed like compiler upgrades. CI
performs:

1. provider compilation with warnings as errors;
2. an exported-symbol check;
3. ABI query, diagnostic-buffer, invalid-input, and zero-device tests against
   the real shared library;
4. deterministic non-zero positive and proven-negative searches through the
   production SLM layout and work-group geometry on oneAPI's CPU OpenCL runtime
   with its compiler-default GRF policy;
5. fingerprint vectors and hostile device-result validation tests; and
6. an ELF dependency, device-image, and RPATH inspection.

The current Intel DPC++ compiler and Linux container are documented in Intel's
[DPC++ getting-started guide](https://intel.github.io/llvm/GetStartedGuide.html)
and [2026 compiler release notes](https://www.intel.com/content/www/us/en/developer/articles/release-notes/oneapi-dpcpp/2026.html).
CPU OpenCL execution checks the SYCL kernel source, SLM command group, memory
ownership and host-side validation. It does not exercise the GPU-only automatic
GRF property, Level Zero backend, Intel GPU code generation or Xe hardware, and
CI output must not call it hardware qualification.

The AppImage places the provider and its reviewed redistributable runtime
closure under an application-owned directory, for example:

```text
usr/bin/keysearcher
usr/bin/keysearcher-providers/libkeysearcher_gpu_sycl.so
usr/bin/keysearcher-providers/intel/<runtime libraries>
```

The provider uses an origin-relative RPATH to find its private application
runtime. The worker's provider directory is resolved relative to its own
executable. Users must not set loader environment variables. The package
records its owned runtime dependency closure, licences and checksums in its
manifests and SPDX software bill of materials. Inclusion in the beta is not
hardware-qualification evidence.

If the provider library, packaged runtime, host Level Zero loader/driver, or
Intel GPU is absent, automatic discovery logs one concise warning and
continues. A server with an unrelated display adapter must not fail startup.

## Verification gates

### Compile and device-independent gates

The provider PR is not ready for merge until the pinned toolchain compiles it
and its device-independent suite passes. That suite checks ABI negotiation and
invalid arguments, bounded diagnostics, clean zero-device discovery, stable
fingerprint vectors, hostile match rejection, exported symbols, private
RUNPATH policy, runtime dependencies, and the presence of a compiled SYCL
device image.

Callback behaviour, queue and allocation lifetime, split-batch accounting,
work-record boundaries, kernel/reference equivalence, and match-buffer
overflow all require a functioning Intel device. They are part of the hardware
gate below rather than claims made by compile-only CI. Hardware equivalence
tests must report the first differing group, ordinal, expected output, and
actual output. The CUDA implementation is useful comparison evidence but is not
the oracle; `cmd05.cpp` remains authoritative.

### Intel Arc Pro hardware gate

Before release, an unowned Intel Arc Pro machine must run:

- provider enumeration twice across a reboot, confirming the same Level Zero
  UUID-derived ID;
- the generic offline self-test and automatic pre-registration self-test;
- server-issued positive and negative diagnostics;
- the first three duplicated canonical work units with matching counts and
  results from an independently verified backend;
- boundary intervals containing partial launch batches and a maximum-size
  fibre;
- a sustained search long enough to expose asynchronous failures, throttling,
  and result-buffer reuse defects; and
- startup with the Intel device disabled or driver unavailable, confirming
  graceful CPU/FPGA-only operation.

Record the GPU model, PCI ID, Level Zero driver version, provider version,
configuration fingerprint, commands, rates, duration, and complete pass/fail
output. Until this gate passes, release notes must say “compile-tested; Intel
hardware qualification pending.”

## Interaction with other platform work

The dynamic loader, provider registry, executor selection, and generic
self-test are shared with the HIP provider. They should land once and be
consumed by both provider branches. Intel-specific code must not add another
loader, another GPU CLI syntax, or provider-specific duplicate-work policy.

Windows support is independent of the SYCL kernel but not of provider loading.
The Linux provider uses ELF RPATH and `dlopen`; a future Windows worker needs the
same provider-instance lifetime model with `LoadLibraryEx` and an
application-owned DLL directory. Do not weaken the Linux trusted-path policy to
make that future port superficially similar.

## Implementation sequence

1. Land the generic dynamic loader and provider lifetime ownership.
2. Land the provider-neutral executor registry and offline/automatic self-test.
3. Implement canonical work-record construction and its reference tests.
4. Instantiate the shared bitsliced core in a SYCL kernel and implement
   host-side result validation.
5. Add provider enumeration, UUID identity, fingerprinting, benchmark, and ABI
   error translation.
6. Add the pinned oneAPI compile workflow and AppImage staging checks.
7. Include the provider and reviewed runtime closure in beta MultiGPU
   AppImages for remote hardware testing.
8. Qualify on Intel Arc Pro hardware and attach the evidence before describing
   the provider as supported.

Steps 3 through 6 may be developed before hardware is available, but the
provider must not be advertised or merged as supported until step 7 passes.
