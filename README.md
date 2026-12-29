# keysearcher

Portable worker and reference code for the distributed CMD05 key search. It
contains the independent canonical transform, runtime-selected AVX2/SSE2 CPU
backends, the CUDA backend, the version-2 FPGA UART backend, and Linux, macOS
and Windows workers that register, benchmark, lease work, report candidates and
complete work through worker API v1.

The worker execution and ELF/AppImage distribution model are maintained in the
control-plane repository's [worker execution specification](https://github.com/philpem/keysearcher-dash/blob/master/docs/worker-execution.md).

The recovered nonlinear function is derived from `hacktv/src/eurocypher.c` at
commit `8784354` and is GPLv3 code. This repository is consequently GPLv3-or-later.

## Build and test

The network worker requires libcurl and SQLite development headers. Linux and
Windows x86-64 builds use AVX2 where available and otherwise use the baseline
SSE2 instruction set. macOS arm64 builds use the portable CPU implementation
and can include the native Metal backend for Apple7 (M1) and newer GPUs. Linux
supports the CUDA and FPGA backends; Windows supports CUDA. Windows and macOS
have native identity and credential-storage boundaries; network TLS remains
owned by the selected libcurl build.

On Debian or Ubuntu, install the worker dependency with:

```sh
sudo apt-get install libcurl4-openssl-dev libsqlite3-dev
```

```sh
cmake -S . -B build -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

An ordinary checkout build reports a seven-character Git revision in its
human-facing worker version, for example `0.8.4+g0123456`, when registering
with the server. Git source archives retain the complete revision through
`.git_archival.txt`; official release builds supply their tag-derived version
explicitly and retain that version.

On an Apple Silicon Mac, Homebrew can provide the host dependencies and Xcode
provides the offline Metal compiler. The explicit prefix list avoids depending
on which SDK versions expose system curl and SQLite development metadata:

```sh
brew install cmake curl sqlite3
cmake -S . -B build-macos \
  -DCMAKE_BUILD_TYPE=Release \
  -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON \
  -DKEYSEARCHER_BUILD_FPGA=OFF \
  -DKEYSEARCHER_BUILD_METAL=ON \
  -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=13.0 \
  -DCMAKE_PREFIX_PATH="$(brew --prefix curl);$(brew --prefix sqlite3)"
cmake --build build-macos
ctest --test-dir build-macos --output-on-failure
```

The build embeds the compiled Metal library in `keysearcher_worker`; users do
not need the Metal compiler or a developer signature to run the resulting
command-line executable. Set `KEYSEARCHER_BUILD_METAL=OFF` for a CPU-only
binary. Apple7 and Apple8 use distinct kernel entry points so M1 and M2-family
profiles can be measured and tuned independently while sharing the exact CMD05
core.

### Core Linux release

The canonical `keysearcher-linux-x86_64` release contains CPU, FPGA UART and
NVIDIA CUDA execution in one ELF. Build it locally with Docker; the host does
not need a CUDA toolkit, compiler, CMake or development headers:

```sh
./scripts/build-core-release.sh dist/core
```

The first build downloads the pinned CUDA development image and therefore uses
several gigabytes of network traffic and Docker storage. Later builds reuse its
layers. The build compiles checksum-pinned curl 8.24.0, OpenSSL 3.5.10 LTS and
SQLite 3.55.0 as static libraries, runs the complete test suite, strips the ELF,
checks its runtime-library boundary, starts it without loader overrides, and
emits a SHA-256 checksum, third-party licences and an SPDX software bill of
materials.

The release targets glibc 2.35 or later and NVIDIA compute capabilities 6.1,
7.5, 8.6 and 8.9. CUDA absence or driver incompatibility is a warning rather
than a startup failure. TLS certificate validation uses the host CA bundle at
`/etc/ssl/certs/ca-certificates.crt`.

Pull requests build and verify the same release recipe. A push or merge to
`master` additionally uploads `keysearcher-core-linux-x86_64` as a GitHub Actions
artifact. The core job's `DT_NEEDED` allow-list deliberately permits only the
Linux/glibc boundary; it fails if curl, SQLite, OpenSSL, the CUDA runtime or the
C++ support libraries accidentally become dynamic runtime dependencies.

Publishing a GitHub prerelease starts the `Build Linux release candidate`
workflow. It checks out the release tag rather than `master`, repeats the
pinned core build and compile tests, packages the result with its licences and
software bill of materials, and attaches the archive and its SHA-256 checksum
to that prerelease. A full release is a separate operator-approved promotion
after the downloaded archive passes the documented hardware checks.
Raw qualification reports are local diagnostic output and are not release
assets. Promotion requires the privacy-bounded aggregate qualification
attestation as a release asset; it records whether each backend result was
fresh or inherited from an unchanged qualification generation.
The archive contains only the latest hardware-qualified protocol-v3 production
FPGA image and its operator handover. That bitfile and its checksum are also
attached as standalone assets so an FPGA host does not need to download the
full client. Historical images remain in Git for provenance, not as release
choices.
An existing release can be rebuilt from the Actions page or with:

```sh
gh workflow run release.yml --ref master -f tag=v0.8.4
```

The manual path replaces assets with the same names, which makes a failed or
expired candidate build recoverable without moving the tag. The replacement
needs a new aggregate attestation; physical runs may be inherited for backend
qualification generations which have not changed. The workflow refuses a
release which is no longer marked as a prerelease. Qualification and promotion
commands are documented in
[`docs/release-qualification.md`](docs/release-qualification.md).

### CUDA engine from source

The optimized CUDA fibre engine and worker backend are an off-by-default build.
Configure the target architecture explicitly for release hardware; for example,
Ada Lovelace GPUs such as the RTX 4060 use compute capability 8.9:

```sh
cmake -S . -B build-cuda \
  -DKEYSEARCHER_BUILD_CUDA=ON \
  -DKEYSEARCHER_BUILD_WORKER=ON \
  -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-cuda --target keysearcher_worker keysearcher_cuda_fibre
```

The standalone diagnostic accepts campaign targets at runtime:

```sh
./build-cuda/keysearcher_cuda_fibre \
  --fibre-search 5090331686 1 --target d79f844a0369d048
```

The versioned C GPU-provider contract is declared in
`include/keysearcher/gpu_provider.h`. Its conformance test covers ABI
negotiation, enumeration, handle ownership, benchmarking, search callbacks and
bounded caller-owned results. CUDA is statically linked but is registered
through the same provider registry as optional shared libraries. On Linux the
registry checks only adjacent `keysearcher-providers/libkeysearcher_gpu_hip.so`
and `keysearcher-providers/libkeysearcher_gpu_sycl.so` files. Missing files are
silent; rejected providers produce a warning without preventing CPU, FPGA or
another GPU provider from starting. The HIP and SYCL providers are compiled and
their production kernels receive small CPU/simulator correctness tests, but
neither test substitutes for physical-hardware qualification.

The Intel provider is built separately with the pinned oneAPI toolchain:

```sh
cmake -S providers/sycl -B build-sycl \
  -DCMAKE_CXX_COMPILER=icpx \
  -DKEYSEARCHER_SOURCE_DIR="$PWD"
cmake --build build-sycl
ctest --test-dir build-sycl --output-on-failure
```

This produces `libkeysearcher_gpu_sycl.so`; installing it in the adjacent
`keysearcher-providers/` directory makes it discoverable by the ordinary
worker. Beta MultiGPU AppImages bundle its private application-runtime closure
and licence notices while using the host's Level Zero loader and Intel compute
driver. The beta production kernel uses plane-major shared local memory with a
64-work-item group and Intel's per-kernel automatic general register file
(GRF) selection. The former private-memory kernel and compiler-default-GRF
variants remain available to the offline performance capture for direct
comparison and rollback evidence. The production SLM layout and work-group
geometry are smoke-tested through oneAPI's CPU OpenCL runtime with its default
GRF policy; that CPU compiler rejects the Intel GPU-only automatic-GRF option.
The production option is compile-checked, but the complete new default still
needs Intel Level Zero performance and correctness confirmation on physical
hardware. The exact gates are documented in
[`docs/intel-sycl-provider.md`](docs/intel-sycl-provider.md).

Use the same build's durable network worker with a state directory. It discovers
each usable registered GPU, retains the provider's stable identity rather than
an enumeration ordinal, and gives it an independent executor database. CUDA
UUIDs and existing `--gpu cuda-UUID` selections remain unchanged. GPU searches
report every candidate and continue through the complete work unit; they do not
stop after the first key.

### Optional AMD HIP provider

The Linux HIP provider is a separate shared object and never adds ROCm as a
dependency of the core CPU, FPGA and NVIDIA executable. Build it with the
pinned ROCm container used by CI, or with an equivalent local ROCm 7.2.1
toolchain:

```sh
cmake -S providers/hip -B build-hip \
  -DKEYSEARCHER_SOURCE_DIR="$PWD" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --parallel
ctest --test-dir build-hip --output-on-failure
python3 providers/hip/check_provider_elf.py \
  build-hip/libkeysearcher_gpu_hip.so
```

Install `libkeysearcher_gpu_hip.so` as
`keysearcher-providers/libkeysearcher_gpu_hip.so` beside the worker. Its
packaged HIP runtime belongs below the provider's `$ORIGIN/amd` runpath; users
must not set `LD_LIBRARY_PATH` or `LD_PRELOAD`. A missing provider, runtime or
AMD device leaves CPU, FPGA and other GPU executors available.

The provider reuses the canonical fibre scheduler and shared word-bitsliced
CMD05 core. It sorts every match and checks its work-record range and canonical
key reconstruction before reporting it. The generic host adapter independently
checks candidate verification and exact interval counts. CI establishes
compilation, ABI and zero-device behavior. An AMD Radeon RX 7800 XT has also
passed correctness qualification and sustained campaign work; broader AMD
hardware coverage, performance evidence and soak testing remain in progress.
Beta MultiGPU AppImages include the provider to gather that evidence without
narrowing support to one tested product.

For repeatable GPU tuning evidence, the worker can test every implementation
variant supplied by the selected AMD or Intel provider. Each variant must pass
the ordinary fixed and randomized correctness qualification before it is
timed. The worker then runs two warm-up and twenty measured rounds. Within each
round it uses a rotating forward/reverse order, and reports each variant's
paired change from production. This keeps clock and temperature drift from
always favouring whichever variant was enumerated first, allowing one capture
to answer work-group-size, storage-layout and launch-bound questions.

The mode is entirely offline: it does not read node state, contact the campaign
server or submit work. The log includes the public GPU model, worker/source
identity, runtime and driver versions, architecture, benchmark workload,
compiler-reported kernel resources and occupancy, correctness counts, every
rate sample, wall and HIP device time, available per-sample
temperature/power/utilization, ordinary rate summaries, and paired comparison
statistics. Providers using the older performance ABI continue to produce the
fields they support. The log omits the local stable device ID and node identity.
The diagnostic never changes campaign policy at runtime merely because a
variant wins its benchmark. The provider's compiled beta default is the
plane-major shared-local-memory WG64 automatic-GRF variant; changing that
default remains a reviewed release decision.

```sh
./keysearcher-multigpu-x86_64.AppImage \
  --gpu-performance-log keysearcher-gpu-performance.log
```

During kernel optimization, `--gpu-benchmark FILE` runs the same balanced,
interleaved v2 capture with one warmup and five measured samples, but skips the
fixed and randomized correctness qualification. The log records
`mode=benchmark` and marks each variant `qualification=skipped`; it is timing
evidence only and must not be used to qualify a backend or release.

The Metal provider uses this path to compare the production 128-thread launch
against work-group sizes 32 and 64, a compiler-declared 128-thread pipeline
limit, larger command-buffer batches (1,024 and 2,048 records), compact round
state with a unified round loop, and threadgroup storage layouts (WG128
row-major key planes, WG64 plane-major key planes, and WG64/WG32 plane-major
key and data planes targeting Apple GPU's 128-register limit). Metal records
command-buffer GPU time as well as wall time so launch overhead can be
distinguished from kernel execution. These entries are offline experiments
only; campaign work always selects the production policy.

Use `--gpu STABLE-ID` as well when a machine has several GPUs and only one
should be tested. Each completed field is flushed immediately, so the partial
log remains useful if a later sample encounters a driver or device failure.
Stop the ordinary Keysearcher service and other GPU workloads first; initial
and per-sample utilization are recorded, but the benchmark cannot compensate
for a competing process.

### MultiGPU beta AppImage

`keysearcher-multigpu-x86_64.AppImage` contains the core CPU, FPGA and NVIDIA
worker plus the AMD HIP and Intel SYCL providers. The host supplies its vendor
kernel/compute driver, the Intel Level Zero loader where applicable, and
low-level system libraries shared with those drivers. Provider libraries use
private origin-relative RUNPATHs for their pinned application runtimes, so
users must not set `LD_LIBRARY_PATH` or `LD_PRELOAD` and do not need to install
the complete ROCm or oneAPI toolkits.

```sh
chmod +x keysearcher-multigpu-x86_64.AppImage
./keysearcher-multigpu-x86_64.AppImage --list-devices
```

AMD and Intel support in this package is beta. Both providers run the common
fixed and random positive/negative self-tests before campaign work. AMD has
initial RX 7800 XT field qualification; Intel's production SYCL kernel has CPU
OpenCL smoke coverage, but its new shared-local-memory WG64 automatic-GRF
default still awaits Level Zero hardware evidence. An explicit
offline diagnostic bundle can capture bounded
failure evidence without stable GPU identifiers or campaign material.

Developers and release engineers can build the same package without installing
GPU SDKs locally; Docker performs the pinned ROCm and oneAPI builds:

```sh
./scripts/build-multigpu-appimage.sh dist/multigpu
```

GitHub Actions retains BuildKit layers for the HIP, SYCL and final assembly
stages. Provider sources, headers, compiler options, target architectures and
pinned SDK images are all cache inputs, so changing any of them performs a full
provider rebuild. The exact Git revision is compiled into a small identity
source after that boundary; packaging-only commits therefore reuse the device
code while still relinking and running the complete provider test suite.

The output includes SHA-256 checksums, an SPDX 2.3 software bill of materials
and third-party notices. Pull requests and `master` builds exercise the same
packaging path; prereleases attach the AppImage beside the core Linux archive.

## Run a worker

For the normal public campaign, no arguments are required:

```sh
./keysearcher_worker
```

The worker connects to `https://keysearcher.philpem.me.uk`, stores its private
identity and executor databases under `$XDG_STATE_HOME/keysearcher` (or
`$HOME/.local/state/keysearcher`) on Linux and `%LOCALAPPDATA%\Keysearcher` on
Windows, enables the CPU at idle priority, and uses every supported GPU it can
discover. FPGAs remain explicit because their UART device and operator-stable
name cannot be discovered reliably. Missing GPU runtimes and systems with no
supported GPU are harmless.

After registration, one executor prints a one-time private link for naming the
shared contributor node and adding an optional public description. Open the
link in a browser; do not publish it. The public contributor table also shows
the worker-reported CPU or GPU product model and current rate for each
campaign-participating executor. Product labels never include the worker's
stable device ID, serial number, hostname or local device path.

In single-executor mode the state database contains the node UUID, executor UUID,
backend kind, bearer credential, current assignment checkpoint and pending
idempotency keys. A CPU identity cannot be reused for a CUDA or FPGA backend.
The database and its SQLite sidecars are created for owner-only access and must
remain private. Plain HTTP is rejected except for localhost development.
GET requests and idempotent POST and PUT requests retry transient network
failures and HTTP 408, 425, 429, 500, 502, 503 and 504 responses up to four
attempts. Retries use bounded exponential delays, honor a server `Retry-After`
value up to 30 seconds and keep the same durable idempotency key across attempts
and process restarts. Certificate, request and local response-buffer failures
remain fatal rather than being hidden by retries.

```sh
./build/keysearcher_worker \
  --server https://search.example.org \
  --state "$HOME/.local/state/keysearcher/worker.db" \
  --backend cpu --cpu-threads 4 --cpu-priority idle
```

`--cpu-threads` runs that many complete fibres in parallel. Candidate reports
and durable checkpoints remain ordered and single-threaded after each batch.
`--cpu-priority idle` applies Linux nice level 19 or Windows idle thread
priority only to CPU search threads, so computation yields CPU time to
normal-priority applications without demoting GPU, network or checkpoint
orchestration. Both options are
valid only with the CPU backend. By default, the worker uses idle priority and
one fewer than the process-visible physical cores. This avoids assigning both
simultaneous-multithreading siblings while leaving a core available for the
operating system and foreground applications. If physical topology is not
available, it reserves one logical processor instead; a single-core system
still receives one worker thread. Hybrid performance/economy cores are counted
as physical cores and left to the operating-system scheduler rather than being
pinned by the client. Explicit options always override this policy.
A CPU executor is selected automatically only when no selected GPU or
configured FPGA backend initializes successfully. Accelerator search typically
dominates the same host's CPU throughput, so running both by default consumes
additional power for little extra campaign progress. Any CPU-specific option
explicitly keeps the CPU alongside accelerators. A bounded startup benchmark
then requires an automatically selected CPU to sustain at least 50,000
candidates/s across its configured threads. `--cpu-min-rate N` changes that
aggregate threshold; zero disables it. Explicit CPU selection and CPU-specific
options make the CPU required, so a below-threshold result is a clear startup
error rather than a silent omission.

To override the power-conscious default and run CPU and accelerators
concurrently, supply a CPU-specific option and use an owner-only state
directory. One or more FPGAs can be added explicitly to the same invocation:

```sh
mkdir -m 700 "$HOME/.local/state/keysearcher/node"
./build-cuda/keysearcher_worker \
  --server https://search.example.org \
  --state-dir "$HOME/.local/state/keysearcher/node" \
  --cpu-threads 4 --cpu-priority idle \
  --fpga fpga-a=uart:/dev/serial/by-id/usb-example-a,max-tiles=5 \
  --fpga fpga-b=uart:/dev/serial/by-id/usb-example-b
```

The directory contains one fixed-format `node.identity` file and an independent
SQLite database for each executor. This lets executors run concurrently and
recover assignments independently without registering separate node UUIDs.
GPU discovery and initialization are permissive: a missing runtime, an unusable
device or a host with no supported GPU retains the CPU fallback. Use
`--no-gpus` to disable discovery, repeated
`--gpu STABLE-ID` options to select named devices (including stable IDs issued
by HIP and SYCL providers), or `--require-gpu` to make an empty selection fatal.
Use `--no-cpu` to prohibit even the CPU fallback. CPU-specific options cannot
be combined with `--no-cpu`; `--cpu-threads` remains a thread count in the range
1 through 256 rather than using zero as a second disable mechanism.
`--list-devices` prints a labelled table of provider kinds, stable IDs and
device names without registering a node, and does not require server or state
arguments. The legacy `--backend cuda`
option remains available and selects only the built-in CUDA provider as an
explicit requirement.

GPU execution defaults to a 100% duty cycle. `--gpu-duty-cycle PERCENT`
limits the average device-active fraction to 5 through 100 percent for every
selected GPU. Pacing happens only after a synchronized device batch has
completed and its candidates and durable progress have been delivered; the
worker never suspends a running kernel or delays a checkpoint inside a batch.
The reported benchmark is reduced to the configured sustainable rate so the
server does not assign work at the unrestricted short-benchmark rate. Shutdown
interrupts an in-progress pacing delay promptly. Lower duty cycles trade
throughput for reduced average heat, power and contention; they are not a
temperature or power safety limit.

At startup and with the existing 30-second assignment progress report, GPU
executors log any available temperature, board-power and busy-percentage
measurements. HIP reads Linux DRM hwmon files matched by PCI address. CUDA
dynamically loads NVIDIA Management Library (NVML) and matches its device by
PCI bus ID; Linux builds fill any missing fields from hwmon when available.
NVML is not a required runtime dependency. A driver may expose only some
fields. SYCL/Level Zero and systems without a usable management source report
telemetry as unavailable and continue computing. Keysearcher never changes a
driver power limit, clock, fan setting or other machine-global policy.

Every selected executor runs immutable one-candidate smoke-test vectors before
it is benchmarked, its executor state database is opened, or it is registered.
The positive vector must recover `00000000000000`; the negative vector must
recover no key. A three-fibre interval additionally checks that progress
increases and ends at the exact interval boundary, after which the positive is
repeated to expose state retained between searches. GPU executors then
receive a fresh random challenge constrained to a maximum-size fibre, search
all 16,777,216 candidates for the corresponding reference output, and search a
separately constructed one-candidate fibre which cannot match. This guarantees
that bounded GPU implementations cross launch boundaries on every startup.
Exact candidate counts and completed-fibre progress are required, and every
reported candidate is checked independently with the portable reference
implementation. A failure prevents that executor from contacting the server.

The same check can be run locally without a server, identity or state database.
Normal backend selection options apply. Human mode labels each executor, states
which checks passed, gives exact vector counts and names the backend
implementation. `--self-test-json` is the machine-readable mode and additionally
reports backend kind, version and configuration fingerprint. GPU results also
include the randomized positive and negative counts; the ephemeral challenge
key is never logged:

```sh
# Host CPU plus every automatically discovered GPU.
./build/keysearcher_worker --self-test

# One explicitly configured FPGA, without admitting the host CPU.
./build/keysearcher_worker --self-test --backend fpga \
  --fpga fpga-a=uart:/dev/serial/by-id/usb-example-a
```

This local test detects configuration, driver and hardware faults. Passing it
does not change server reputation or trust, replace server-issued diagnostics,
or bypass initial duplicate work and later audit policy. In particular, an
untrusted host can fabricate local output, so operators must not use a PASS as
evidence that a third-party node is honest.

### Operator output

The worker identifies its exact version and project URLs at startup. Human
status and error messages are written to standard error, leaving standard
output available for JSON reports and device tables. Concurrent executors use
labels such as `[Host CPU]` so complete log lines remain attributable and do not
interleave.

Startup checks remain quiet when they finish within three seconds. Slower checks
show exact completed-vector percentages and repeat a heartbeat every five
seconds. The backend benchmark does not expose an exact internal work total, so
its heartbeat says `still running` rather than presenting a guessed percentage.
The final benchmark result reports the measured candidate rate.

During campaign work the worker reports assignment receipt, periodic completion
and rate, candidate retention and server acknowledgement, completion or release,
control-plane outage transitions, and the transition into idle polling. Pressing
Ctrl+C once requests a draining shutdown; pressing it again abandons the current
assignment at a durable boundary. Both requests and final shutdown completion
are reported explicitly.

### Privacy-safe field diagnostics

Beta testers can write a bounded diagnostic bundle when an optional GPU
provider fails. This mode is offline and never uploads the result. Supply the
SHA-256 published for the exact downloaded artifact:

```sh
./keysearcher-linux-x86_64 \
  --diagnostic-bundle keysearcher-diagnostic.json \
  --artifact-sha256 64_HEXADECIMAL_DIGITS \
  --gpus auto
```

Add `--state-dir /path/to/existing/state` to include the project-issued node
UUID. That UUID lets an administrator correlate the report with server-side
assignments, so publishing the file links the issue to that pseudonymous node.
The node credential is never included and the command does not create a node.

The output is a new owner-only file; an existing file is not replaced. Review
it before attaching it to an issue. Provider diagnostics are bounded and
redact common paths, physical UUIDs, PCI addresses and credential-like tokens,
while retaining the failed operation and vendor status text needed for remote
diagnosis. Device stable IDs, names, environment variables, command lines,
campaign work, targets and candidate keys have no fields in the schema.

The command runs the common positive, negative and maximum-fibre conformance
vectors. If the first run fails it retries once with a newly constructed
backend and records whether the failure recurred. A non-zero exit status means
discovery or conformance failed; the bundle is still written. Stage durations
and the UTC capture time are the only intentionally non-deterministic fields.

Release engineers must qualify the exact packaged archive rather than a nearby
build. The states, privacy boundary, ten-minute soak and machine-readable report
procedure are defined in [Client release qualification](docs/release-qualification.md).

FPGAs are never probed or inferred from generic serial devices. Each repeated
`--fpga NAME=uart:/absolute/path[,max-tiles=N]` option creates an independently
recoverable executor named by the operator; stable `/dev/serial/by-id` paths
are strongly preferred over `/dev/ttyUSBN`. The optional per-board tile limit
caps the active-mask population while requests and responses retain the
physical geometry reported by the FPGA. Build `0x00020019` uses that mask to
gate each tile's fast clock. Set `max-tiles=5` on the PCIe-powered thinclient;
enabling all six tiles exceeds its host/card power envelope and can reset and
unprogram the FPGA. Six-tile operation requires the external 12 V card supply.
The client supports protocol versions 2 and 3
and checks the image geometry, version-specific feature flags, CRC and sequence
echo before accepting work.
On connection it prints the raw build ID and feature word together with the
human-readable feature names, geometry, effective tile limit and clocks. The
build ID is an opaque image identity: the `0x0002` prefix used by current images
has no defined meaning and must not be parsed as a protocol or hardware version.
The feature-bit definitions are recorded in
[`fpga/bitstreams/README.md`](fpga/bitstreams/README.md).
It keeps each UART exclusively open for the executor lifetime, uses monotonic
session sequence numbers and rechecks image capabilities between search batches.
Malformed or timed-out exchanges are retried with the same sequence number;
valid negative responses are never retried or converted into errors. Bitstream
build IDs must change when logic changes because protocol v2 cannot distinguish
a same-ID image reloaded through a separate programming interface.
It accepts one to eight reported tiles with a positive, uniform lane count and
sizes each search request from the capability response. This preserves
compatibility with protocol-v2 geometries while supporting protocol-v3
matching-batch responses without a separate client build. Builds `00020001`
through `00020007` contain a repeated-command false-negative defect and have
been removed; they must not be used for distributed search.
Build `00020008` also advertises a read-only System Monitor endpoint. The client
prints one advisory startup/self-test snapshot containing raw and converted die
temperature, VCCINT and VCCAUX values. Telemetry is never sent to the server and
cannot admit, reject, throttle or stop search work. The project's current
qualification board returns unreliable readings, possibly because its System
Monitor VDDA supply is absent; this is a property of that board, not the
telemetry protocol or other users' hardware.
Retained images, qualification states and checksums are recorded in
[`fpga/bitstreams/README.md`](fpga/bitstreams/README.md).
Linux release archives also include example systemd units and an optional
containerized iMPACT helper which programs a qualified FPGA image before the
worker starts. See [Linux system service](docs/linux-service.md) for installation,
boot ordering, multiple-programmer selection and update instructions.
Protocol v3 additionally reports the first matching physical-lane batch. The
client scalar-verifies every candidate in that bounded batch and emits every
confirmed key. An overflow flag, malformed batch metadata, or a protocol-v2
match cannot silently narrow recovery: overflow and v2 select the complete
fibre, while malformed metadata is rejected. Complete-fibre recovery uses
runtime-selected AVX2 or baseline SSE2 bitslicing, then confirms every SIMD
match with the scalar reference verifier.
This recovery remains available when the host CPU was too slow to be admitted as
an ordinary search executor. A failed board does not stop CPU, GPU or other FPGA
executors.

The legacy `--state FILE` form remains CPU-only by default. On a single-GPU host,
`--backend cuda` retains the old one-GPU state-file mode. Multiple executors
require `--state-dir` so each can recover its own assignment.

### Windows CPU and NVIDIA worker

The Windows x86-64 build supports CPU and NVIDIA CUDA execution and uses the
same server protocol and durable SQLite recovery as Linux. The worker always
requires `--state-dir` on Windows and creates or verifies a protected,
owner-only directory so the node credential, database and SQLite sidecars share
one access-control boundary. Reparse points are rejected for the directory,
node identity and database.

The release is built with CUDA Toolkit 12.9.1 for compute capabilities 6.1,
7.5, 8.6 and 8.9. The CUDA runtime is statically linked, so users do not install
the Toolkit or place a CUDA DLL beside the executable. CUDA availability is
checked during GPU enumeration. A missing or incompatible NVIDIA driver emits a
warning and leaves CPU execution available; explicit CUDA selection still fails
when no CUDA device is usable.

```powershell
.\keysearcher_worker.exe `
  --server https://search.example.org `
  --state-dir "$env:LOCALAPPDATA\Keysearcher" `
  --no-gpus --cpu-threads 4 --cpu-priority idle
```

CI and tagged releases build and test this executable with MSVC and the pinned
CUDA 12.9.1 toolkit on `windows-2022`. Dependencies
come from the repository's pinned vcpkg manifest. The portable CMD05 reference,
curl and SQLite are statically linked, while curl uses Windows Schannel for TLS
and the native Windows certificate store. Certificate and hostname verification
remain enabled; the worker has no private certificate bundle or insecure
fallback. CI inspects the final executable's dynamic dependencies to prevent an
accidental project, curl, SQLite, OpenSSL or CUDA runtime DLL dependency.
Successful pushes to `master` publish
`keysearcher-windows-x86_64`, including a SHA-256 checksum and dependency
report, as a GitHub Actions artifact. Tagged prereleases additionally attach a
versioned Windows ZIP and its SHA-256 checksum alongside the Linux assets. The
tagged workflow repeats `--version`, help, device-list and CPU self-test smoke
checks against the packaged executable before publication. Hosted CI has no
NVIDIA device, so its CUDA contract test skips after proving that missing driver
support does not prevent worker startup. Physical Windows CUDA qualification
depends on user hardware reports.

The first CI run for a new Windows dependency graph compiles the pinned vcpkg
packages and saves their binary archives. Later runs restore those archives by
operating system, architecture and static triplet; an exact manifest match is a
full cache hit, while the restore prefix lets unchanged packages survive a
manifest update. CI verifies that installation populated the cache, then saves
it before compiling the project so a later project failure does not discard the
completed dependency work. No removed or experimental GitHub Actions vcpkg
backend is used.

Use `--register-only` when an administrator needs to mark a project-controlled
executor as trusted before it begins work. The worker prints `Node UUID:` once
after loading or creating its durable identity; give that UUID to the
administrator performing the trust operation. A normal invocation benchmarks
once, then requests assignments until it is stopped. `--once` retains the
one-assignment mode for scripts and controlled tests. If the process fails
unexpectedly, the next invocation checks the server and resumes its stored
assignment at the next complete fibre boundary. Expired assignments are still
completed as useful late evidence.

`--max-run-time SECONDS` bounds a campaign batch without discarding completed
work. At the deadline the worker stops leasing assignments, finishes each
active assignment and exits successfully. Work requests include the remaining
runtime in `maximum_assignment_seconds`. A server which supports this field
should cap the estimated duration of the returned assignment accordingly.
Actual exit may still overrun the deadline while active work drains.

Every synchronous backend startup, diagnostic, benchmark and assignment search
has a 30-minute liveness deadline. Durable progress resets the assignment
deadline. If a backend makes no progress for that period, the worker asks all
executors to abandon at their next durable boundary, allows 30 seconds for
checkpointing and best-effort server reports, then exits unsuccessfully. The
example systemd service restarts the process with fresh runtime and driver
state; a wedged backend thread is never reused or unsafely cancelled.

The first Ctrl-C or `SIGTERM` requests a draining shutdown: the worker acknowledges
the request, finishes each active assignment and reports its result before exiting.
A second Ctrl-C or `SIGTERM` abandons active assignments at the next complete fibre
boundary. The client sends the server an `execution_error` completion containing
the durable partial candidate count, allowing the work unit to be reassigned
immediately. This second report is deliberately best-effort and bounded; if the
server cannot be reached, the local checkpoint remains available for recovery and
the server can reissue the work after its lease expires.
