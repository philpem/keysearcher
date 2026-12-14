# Client release qualification

The build pipeline and hardware qualification answer different questions. Use
the following terms precisely:

- **compile-tested**: the source compiled and its device-independent tests
  passed. No accelerator execution is implied.
- **startup-smoke-tested**: the packaged worker passed its immutable positive,
  negative and repeated-positive startup vectors on the selected backend.
- **hardware-conformance-tested**: the packaged worker also passed canonical
  boundary, progress and maximum-fibre tests on the selected hardware, followed
  by the requested bounded soak.
- **release-qualified**: release policy accepted all required backend reports
  for the same artifact digest and release profile. A client or single-backend
  report must never grant this aggregate state itself.

HIP and SYCL builds remain **compile-tested; hardware qualification pending**
until a tester returns a passing report from physical hardware. An ordinary CI
skip caused by absent hardware is not qualification evidence.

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
  keysearcher-v0.8.0-beta.1-linux-x86_64.tar.gz \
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
`hardware-conformance-tested`; it never contains `release-qualified`.

## Promotion boundary

The report schema records one backend at a time and stops at
`hardware-conformance-tested`. Release promotion separately checks that every
backend required by the release profile passed against the same archive
SHA-256, source revision, profile and worker version. Server cross-validation
of a new node's first work units is additional containment; it does not replace
this artifact qualification.

## Release engineer procedure

Create and publish a prerelease. Do not publish the tag as a full release:

```sh
tag=v0.9.0-beta.1
gh release create "$tag" --verify-tag --prerelease \
  --title "$tag" --generate-notes
```

The `Build Linux release candidate` workflow checks out that tag and builds the
core package. It then assembles the AMD and Intel beta providers in the pinned
SDK containers. Publication is atomic across both jobs: the workflow attaches
the core archive, FPGA images, MultiGPU AppImage, SPDX inventory,
third-party notices and checksums only after both builds pass. It refuses a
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
```

The AppImage's AMD and Intel providers are beta test components, not additions
to the core release-qualified profile. Their local fixed and randomized startup
self-tests remain mandatory, and testers should return an explicit diagnostic
bundle or hardware-qualification report. Until representative AMD and Intel
hardware gates pass, release notes must say “compile-tested; hardware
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
  --backend-kind fpga --runtime-label protocol-v2-build-00020008 \
  --fpga qualification=uart:/dev/ttyUSB0 \
  --report "$package.fpga.qualification.json"
```

Inspect each JSON file before upload. It must name the same artifact digest,
source revision and `core-linux-x86_64` profile, finish at
`hardware-conformance-tested`, and contain no physical-device UUID, serial,
PCI address, host name, user name or local path. Upload the reviewed evidence:

```sh
gh release upload "$tag" \
  "$package.cpu.qualification.json" \
  "$package.cuda.qualification.json" \
  "$package.fpga.qualification.json"
```

Promotion accepts only the tag. Required backends and the 600-second minimum
come from `packaging/release-qualification-policy.json`; they are not workflow
inputs. That policy also requires FPGA build 00020008 with its five-tile,
360-lane, telemetry-enabled capability fingerprint and checks the packaged
protocol-v2 and protocol-v3 bitfiles' SHA-256 digests. Protocol-v3 build
0002000B is included for board
qualification but does not replace that promotion gate until its non-retrying
hardware suite and soak have passed and the policy is deliberately updated.
The workflow downloads release assets again, checks the archive checksum and
tag revision, rejects missing, duplicate or mismatched reports, attaches an
aggregate `release-qualified` attestation, re-downloads the candidate in the
write-capable job to prevent asset-replacement races, and only then marks the
prerelease as the latest full release:

```sh
gh workflow run promote-release.yml --ref master -f tag="$tag"
```

Rebuilding a candidate deletes its existing per-backend reports and aggregate
attestation because they describe the previous archive. Requalify all required
backends after every rebuild. If evidence is wrong before promotion, delete or
replace the affected report asset and rerun promotion. If a promoted release
must be withdrawn, immediately mark it as a prerelease and clear its latest
status:

```sh
gh release edit "$tag" --prerelease --latest=false
```

That correction cannot revoke copies which have already been downloaded; add
an explicit release note and publish a corrected version. Repository
administrators can bypass GitHub workflows manually, so branch/release access
remains part of the trust boundary. The workflow validates submitted evidence;
the physical hardware runs necessarily happen outside GitHub-hosted CI.

The existing `v0.8.0-beta.1` remains a prerelease. It predates the packaged
profile and aggregate promotion evidence and is not retrospectively called
`release-qualified`.
