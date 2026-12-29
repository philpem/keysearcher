# Optional GPU provider architecture

This document records the boundary between the core worker and optional GPU
runtimes, and the remaining work needed for AMD HIP and Intel providers. The
current implementation provides the versioned provider ABI, its C++ adapter, a
safe Linux shared-library loader, the worker's provider registry and initial
HIP and SYCL providers. Both providers are compile-tested in pinned toolchains
and receive small production-kernel correctness tests through an AMD instruction
simulator and oneAPI's CPU OpenCL runtime. They are included with private
application-runtime closures in the beta MultiGPU AppImage; host-coupled GPU
driver libraries remain system responsibilities. AMD and Intel hardware
qualification remains a separate gate.

## Installation and failure isolation

The core CPU/FPGA worker must start normally on systems with no GPU runtime, an
unsupported display adapter, or a different vendor's GPU. Vendor SDKs are build
dependencies of provider libraries only; they are not dependencies of the core
executable.

Providers are installed beside the worker in `keysearcher-providers/`. The
worker derives that absolute directory from `/proc/self/exe`; the current
directory, `LD_LIBRARY_PATH`, `LD_PRELOAD`, and provider-path environment
variables do not participate in discovery. The registry tries only the
package-owned `libkeysearcher_gpu_hip.so` and
`libkeysearcher_gpu_sycl.so` filenames. A missing allowlisted file is normal
absence. An insecure, malformed, unloadable or ABI-incompatible file is
isolated to that provider and reported as an operator-visible diagnostic.

The loader rejects symbolic links, non-regular files, files writable by group
or other users, and provider directories writable by group or other users. It
holds an inspected descriptor and verifies that the pathname still has the same
device/inode identity immediately after `dlopen()`. Loading by pathname keeps
ELF `$ORIGIN` anchored at the package so private runtimes resolve correctly. A
created backend retains shared ownership of the library until its
provider-owned device handle has been destroyed.

Runtime provider exceptions restart only the affected executor at first, with
durable assignment state recovered by the replacement backend. Three
consecutive failures escalate to a whole-process restart because repeatedly
failed driver or provider state may be process-wide. Other executors drain at
durable progress boundaries before the worker exits where possible.

Package provider-specific application runtimes with a relative runpath such as
`$ORIGIN/amd` or an AppImage-local equivalent. Keep the GNU C/C++ runtime,
`libdrm`, ELF, NUMA and compression libraries, the Intel Level Zero loader and
vendor hardware drivers on the host so they remain compatible with the target
system. The user must not need to alter the dynamic loader environment. A
missing or incompatible host compute driver disables only its provider.

## Registry and worker integration

One registry now owns the built-in CUDA provider and all successfully loaded
optional providers. Executor configuration represents a GPU structurally as
provider name plus provider device index rather than adding a vendor branch.
`SearchBackend` still exposes the provider's server-visible kind (`cuda`, `hip`
or `sycl`), version and configuration fingerprint.

Automatic discovery enumerates every available allowlisted provider, retains
stable provider-specific device identities and continues after one provider
fails. Existing `--backend cuda`, `--gpu cuda-UUID`, public stable IDs and state
filenames remain compatible. A backend retains its provider library after the
registry is destroyed.

## Common offline qualification

Every provider must pass one shared local self-test before its first benchmark
or node registration. The same test must be available as an explicit offline
command for qualification on machines outside the project operator's control.
It prints the provider kind and version, stable device identity, configuration
fingerprint, expected and actual candidate counts, and pass/fail status.

The smoke test uses the existing immutable protocol-v2 diagnostic vectors,
defined once in common client code:

- Positive: target `eef6b057f92c7692`, canonical interval `[0, 1)`, expected
  candidate `00000000000000`, expected candidate count 1.
- Negative: the same target, canonical interval `[1, 2)`, expected no candidate,
  expected candidate count 1.

The common smoke stage also searches a three-fibre interval. Providers may
publish one or several progress updates, but every update must increase and the
last must equal the exact number of completed fibres. It then repeats the fixed
positive vector so retained accelerator state cannot make correctness depend on
the preceding search sequence.

Each GPU initialisation then creates four cryptographically random bytes and
derives a key whose three mirrored byte pairs sum to 255. This retains an
unpredictable runtime target while selecting a maximum-size fibre containing
16,777,216 candidates. The provider must exhaust the fibre and return the exact
key for its portable reference output. It must also exhaust a separately
constructed one-candidate fibre which the reference proves cannot match. The
key and target remain local and are not logged or persisted. This broader check
crosses bounded accelerator launch boundaries without making one public
known-answer case the only exercised path. It is evidence of a working local
device, never evidence that a remote worker is trustworthy.
Server-issued diagnostics, the first three duplicated canonical work units,
ongoing audits, and trusted verification remain authoritative.

The self-test and registry are shared infrastructure, not duplicated inside
vendor providers or the low-level loader. `GpuProviderInstance` carries the
library lifetime required to create and test a backend after discovery.

## AMD HIP implementation

The private `src/gpu` component now owns canonical fibre work generation, key
reconstruction and the 32-lane word-bitsliced CMD05 algorithm. It requires a
32-bit word and one compile-time three-input Boolean truth-table operation.
CUDA supplies that operation with NVIDIA `lop3.b32`; allocation, launch
configuration, constant memory, error mapping and device identity remain in
`src/cuda`.

The HIP provider uses this boundary rather than copying the CUDA kernel:

1. Its device primitive uses a clear portable ternary expression. An
   architecture-specific optimization remains deferred until equivalence and
   performance measurements justify it.
2. Keep HIP allocation, event timing, launches, runtime errors and identity in
   the HIP provider. Do not add HIP conditionals to the shared algorithm.
3. Reuse `src/gpu` work records and host scheduling so canonical arithmetic is
   not reimplemented by the provider.
4. Implement the HIP provider ABI in a shared object. Derive stable identity
   from the HIP device UUID where available, with an explicitly documented
   fallback, and include provider build, kernel revision and `gfx` architecture
   in its configuration fingerprint.

Provider CI uses the pinned ROCm 7.2.1 Ubuntu 24.04 development image recorded
by immutable digest in `.github/workflows/hip-provider.yml`. AppImage packaging
uses ROCm 7.2.1's pinned Ubuntu 22.04 image so its glibc baseline matches the
core worker. The core continues to build without ROCm. CI compiles the real
shared object, tests its ABI and normal zero-device discovery, and checks its
exported symbol, runtime dependencies and origin-relative runpath. Absence of
an AMD device is compile-only evidence, not successful on-target qualification.

Beta packages use ROCm's family-generic `gfx9`, `gfx10.1`, `gfx10.3`, `gfx11`
and `gfx12` code objects for broad compatibility. Exact `gfx1030`, `gfx1100`,
`gfx1101`, `gfx1102`, `gfx1200` and `gfx1201` images cover common supported
discrete Radeon targets from RDNA 2 through RDNA 4 without restricting other
family members to a package that omits their compatible generic image.
An unsupported architecture is reported as a provider failure and does not
disable CPU, FPGA, NVIDIA or Intel executors.

The initial implementation computes the shared round-23 output once per fibre
with the portable host reference before launching the remaining bitsliced
rounds. This is correct but deliberately not presented as the final performance
design. On-target profiling must show whether a HIP preparation kernel is
necessary before a production release.

## AMD acceptance gates

An AMD provider is release-ready only after all of the following evidence is
recorded:

1. Warning-clean provider build in the pinned ROCm toolchain and successful ABI
   and dynamic-loader tests.
2. Randomized and boundary interval equivalence against the scalar reference,
   including exact candidate reconstruction and canonical candidate counts.
3. Both common offline qualification vectors pass on each supported AMD GPU
   architecture.
4. Repeated searches survive cancellation, device errors and process restart
   without corrupting checkpoints or leaking provider state.
5. Sustained benchmark and soak results are recorded with GPU model, stable
   identity, runtime version, provider fingerprint and package digest.
6. A packaged release starts normally on NVIDIA-only, Intel-only, no-GPU and
   unsupported-display-adapter hosts without ROCm installed.
7. Staging completes server diagnostics, the first three duplicated canonical
   work units and normal audit traffic before the node receives unrestricted
   campaign work.

On-target AMD verification has not been performed in the current development
environment. It requires access to an AMD GPU after the portable engine and HIP
provider are implemented.

## Intel SYCL implementation status

`providers/sycl` builds `libkeysearcher_gpu_sycl.so` independently of the core
client. It consumes the shared canonical scheduler and bitsliced core, exposes
only the provider ABI query symbol, discovers Intel Level Zero root devices by
UUID and validates every device-reported match with the portable reference.
Its origin-relative `$ORIGIN/intel` runpath resolves the reviewed runtime
closure carried by the beta MultiGPU AppImage.

The focused, pinned IntelLLVM 2026.2.1 builder compiles the real device kernel
and runs the fingerprint, hostile result-record, dynamic ABI-loader and
ELF-policy tests without an Intel GPU. It omits unrelated oneAPI toolkit
components so the compile gate fits reliably on hosted runners. That evidence
is compilation and host integration testing only. The Intel Arc Pro hardware
gate in
[`intel-sycl-provider.md`](intel-sycl-provider.md) must pass before the provider
is described as supported. Beta multimode releases include it to collect that
field evidence while retaining the hardware-qualification warning.
