# Client release qualification

The build pipeline and hardware qualification answer different questions. Use
the following terms precisely:

- **compile-tested**: the source compiled and its device-independent tests
  passed. No accelerator execution is implied.
- **kernel-smoke-tested**: small positive and negative searches passed through
  the production kernel using a CPU runtime or instruction simulator. Driver,
  target-specific and physical-hardware qualification is not implied.
- **startup-smoke-tested**: the packaged worker passed its immutable positive,
  negative and repeated-positive startup vectors on the selected backend.
- **hardware-conformance-tested**: the packaged worker also passed canonical
  boundary, progress and maximum-fibre tests on the selected hardware, followed
  by the requested bounded soak.
- **hardware-qualified release**: the trusted release engineer completed the
  required CPU, CUDA and FPGA checks on one downloaded release candidate.

HIP and SYCL builds can be **kernel-smoke-tested; hardware qualification
pending** until a tester returns a passing report from physical hardware. An
ordinary CI skip caused by absent hardware is not qualification evidence.

## Artifact contract

`scripts/build-core-release.sh` places `SOURCE_REVISION` and the authoritative
`RELEASE_PROFILE` value `core-linux-x86_64` beside the worker and includes both
in `SHA256SUMS`. The public archive contains that directory beneath one package
root. Qualification hashes the archive before extraction, reads the packaged
metadata and runs only the packaged `keysearcher-linux-x86_64`; it does not
substitute an executable from a build tree.

Run the NVIDIA qualification from a clean download as follows:

```sh
python3 scripts/qualify-release.py \
  keysearcher-v0.8.1-linux-x86_64.tar.gz \
  --backend-kind cuda \
  --runtime-label 580.196.07 \
  --report cuda-qualification.json
```

The default soak is 600 seconds. `--soak-seconds 0` is useful while validating
the procedure, but it is not the release soak. Each iteration has a bounded
timeout, configurable with `--iteration-timeout-seconds`. HIP and SYCL need the
local `--gpu-id` used to select the tested device. CUDA accepts the same option;
use it whenever more than one NVIDIA GPU is present. FPGA needs
`--fpga NAME=uart:/absolute/device/path`. These selectors are passed to the
client but are deliberately absent from the report.

CPU qualification automatically runs the packaged SSE2 and AVX2 implementations
with one thread and four threads. `--cpu-multi-threads` changes the latter count.
The multi-thread configurations divide each maximum-size fibre into disjoint
ordinal intervals, so every configured thread participates in the large vector.
The core Linux profile requires all four configurations; AVX2 absence or a
fallback to another implementation is a failure rather than a skip. Normal
worker startup remains automatically dispatched and does not require AVX2.

`--runtime-label` is an operator-supplied diagnostic annotation, not
machine-verified evidence and not a promotion-policy input. Use only a driver or
runtime version token. Do not put a device ID, serial number or host name in it.

The runner invokes the packaged worker's `--qualification-test-json` mode. Each
iteration runs immutable positive and negative vectors, a three-fibre
progress-contract interval, the fixed positive again, a random maximum-size
positive fibre and a separately proven negative. It validates every positive
and negative count, not merely the total
size of the large fibre. The runner fails when the requested backend is absent,
the client exits with an error, the JSON contract is malformed, backend identity
changes during the soak, or any expected evidence is missing. It writes a
failure report without copying client output or local paths into that report.

## Privacy boundary

Qualification evidence may contain the artifact digest and source revision,
worker and provider versions, backend kind, a deliberately non-unique
configuration class, the runtime label, exact counts and pass/fail results. It
must not contain or hash a device UUID, PCI address, serial number, local stable
ID, display name, FPGA path, host name or user name. Hashing a unique identifier
would leave it linkable and is not anonymisation.

The worker's structured self-test schema enforces this boundary by omitting
local executor presentation fields entirely. Human-readable `--self-test`
output continues to show local selection details for the operator and must not
be used as release evidence.

## Report schema

Schema version 1 records `status` and `qualification_state` at the top level.
`artifact` contains `sha256`, `source_revision`, `worker_version` and `profile`.
`backend` contains `kind`, the operator-supplied `runtime_label`, and
`tested_configurations`. Each tested configuration has a stable `name`, the
binary-reported `provider_version` and `configuration_class`. CPU entries also
contain `cpu_implementation` (`sse2` or `avx2`) and `cpu_threads`; a passing core
CPU report contains exactly `sse2-threads-1`, `sse2-threads-4`,
`avx2-threads-1` and `avx2-threads-4` with the default matrix.

The `backend-conformance` test contains a same-named evidence record for every
tested configuration. `bounded-soak` records `requested_seconds`, actual elapsed
seconds and complete matrix iterations. A single-backend report ends at
`hardware-conformance-tested`; release approval remains an operator decision.

## Promotion boundary

The report schema records one backend at a time and stops at
`hardware-conformance-tested`. Before promotion, the trusted release engineer
checks that every required backend passed against the same archive SHA-256,
source revision, profile and worker version. Server cross-validation of a new
node's first work units is additional containment; it does not replace testing
the packaged client on the controlled hardware.

## Release engineer procedure

Create and publish a prerelease. Do not publish the tag as a full release:

```sh
tag=v0.8.1
gh release create "$tag" --verify-tag --prerelease \
  --title "$tag" --generate-notes
```

The `Build release candidate` workflow checks out that tag and builds the core
package. It then assembles the AMD and Intel beta providers in the pinned SDK
containers and builds the CPU and NVIDIA worker with the pinned Windows CUDA
toolkit and dependency manifest. Hosted Windows CI proves compilation, CPU
fallback and package dependency closure but has no NVIDIA device; Windows CUDA
kernel execution therefore remains user-tested rather than release-qualified.
Publication is atomic across all three builds: the workflow attaches the core
archive, latest FPGA image, MultiGPU AppImage, Windows ZIP, SPDX inventory,
third-party notices and checksums only after every build passes. It refuses a
release which is not marked as a prerelease. Wait for that workflow to pass,
then download and verify the candidate:

```sh
package="keysearcher-${tag}-linux-x86_64"
gh release download "$tag" \
  --pattern "$package.tar.gz" \
  --pattern "$package.tar.gz.sha256"
sha256sum --check "$package.tar.gz.sha256"

gh release download "$tag" \
  --pattern keysearcher-multigpu-x86_64.AppImage \
  --pattern SHA256SUMS \
  --pattern keysearcher-multigpu.spdx.json \
  --pattern THIRD_PARTY.md
sha256sum --check SHA256SUMS

windows_package="keysearcher-${tag}-windows-x86_64"
gh release download "$tag" \
  --pattern "$windows_package.zip" \
  --pattern "$windows_package.zip.sha256"
sha256sum --check "$windows_package.zip.sha256"
```

The AppImage's AMD and Intel providers are beta test components, not additions
to the core hardware-qualification profile. Their local fixed and randomized
startup self-tests remain mandatory, and testers should return an explicit
diagnostic bundle or hardware-qualification report. Until representative AMD
and Intel hardware gates pass, release notes must say “compile-tested; hardware
qualification pending.”

Use the qualification script from the same tagged source. Run all three core
profile backends against that one downloaded archive; do not rebuild it between
runs. The default soak is ten minutes per report. CPU qualification explicitly
tests SSE2 and AVX2 with one and four threads. Use a CUDA selector when more
than one NVIDIA device is available. Replace the example FPGA path with the
actual UART device:

```sh
python3 scripts/qualify-release.py "$package.tar.gz" \
  --backend-kind cpu --runtime-label linux-glibc \
  --report "$package.cpu.qualification.json"

python3 scripts/qualify-release.py "$package.tar.gz" \
  --backend-kind cuda --runtime-label nvidia-580.196.07 \
  --report "$package.cuda.qualification.json"

python3 scripts/qualify-release.py "$package.tar.gz" \
  --backend-kind fpga --runtime-label protocol-v3-build-00020015 \
  --fpga qualification=uart:/dev/ttyUSB0 \
  --report "$package.fpga.qualification.json"
```

Inspect each local report. All three runs must finish with `status: pass` and
`qualification_state: hardware-conformance-tested`, name the same archive
digest, source revision, `core-linux-x86_64` profile and worker version, and
complete the default 600-second soak. The FPGA run must identify production
build `00020015` with its four-tile, 304-lane protocol-v3 capability. Treat any
unexpected skip, warning or configuration difference as a failed release check.

The reports are local diagnostics for the release engineer. Do not upload them
to the GitHub release. Once the checks pass, promote the prerelease from the
default branch:

```sh
gh workflow run promote-release.yml --ref master -f tag="$tag"
```

Running the promotion workflow records the trusted administrator's decision; it
does not repeat or independently prove the physical hardware tests. Requalify
all required backends after every candidate rebuild. Local reports may be
deleted after promotion unless they are useful for investigating a test anomaly.
If a promoted release must be withdrawn, immediately mark it as a prerelease
and clear its latest status:

```sh
gh release edit "$tag" --prerelease --latest=false
```

That correction cannot revoke copies which have already been downloaded; add
an explicit release note and publish a corrected version. The physical hardware
runs necessarily happen outside GitHub-hosted CI.

Releases which predate the packaged qualification profile are not
retrospectively called hardware-qualified, regardless of their current GitHub
release state.
