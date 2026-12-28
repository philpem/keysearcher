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

`scripts/build-core-release.sh` places `SOURCE_REVISION`, `VERSION`, the
authoritative `RELEASE_PROFILE` value `core-linux-x86_64` and
`RELEASE_QUALIFICATION_POLICY.json` beside the worker and includes them in
`SHA256SUMS`. The public archive contains that directory beneath one package
root. Qualification hashes the archive before extraction, reads the packaged
metadata and runs only the packaged `keysearcher-linux-x86_64`; it does not
substitute an executable from a build tree. Promotion also requires the
packaged policy to be byte-for-byte identical to the policy used by the
validator.

Run the NVIDIA qualification from a clean download as follows:

```sh
python3 scripts/qualify-release.py \
  keysearcher-v0.8.4-linux-x86_64.tar.gz \
  --backend-kind cuda \
  --runtime-label 580.196.07 \
  --report cuda-qualification.json
```

The default soak is 600 seconds. `--soak-seconds 0` is useful while validating
the procedure, but it is not the release soak. Each iteration has a bounded
timeout, configurable with `--iteration-timeout-seconds`. HIP and SYCL need the
local `--gpu-id` used to select the tested device. CUDA accepts the same option;
use it whenever more than one NVIDIA GPU is present. FPGA needs
`--fpga NAME=uart:/absolute/device/path[,max-tiles=N]`. These selectors are
passed to the client but are deliberately absent from the report.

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

Schema version 2 records `status` and `qualification_state` at the top level.
`artifact` contains `sha256`, `source_revision`, `worker_version` and `profile`.
`backend` contains `kind`, the operator-supplied `runtime_label`, and
`tested_configurations`. It also contains the packaged
`qualification_generation`, which identifies the backend implementation and
hardware contract exercised by the report. Each tested configuration has a
stable `name`, the binary-reported `provider_version` and
`configuration_class`. CPU entries also contain `cpu_implementation` (`sse2`
or `avx2`) and `cpu_threads`; a passing core CPU report contains exactly
`sse2-threads-1`, `sse2-threads-4`, `avx2-threads-1` and
`avx2-threads-4` with the default matrix.

The `backend-conformance` test contains a same-named evidence record for every
tested configuration. `bounded-soak` records `requested_seconds`, actual elapsed
seconds and complete matrix iterations. A single-backend report ends at
`hardware-conformance-tested`; release approval remains an operator decision.

## Promotion boundary

The report schema records one backend at a time and stops at
`hardware-conformance-tested`. A release may use a fresh report for the current
archive or inherit a report whose backend qualification generation is
unchanged. Fresh evidence remains bound to the exact archive SHA-256, source
revision, profile and worker version. Inherited evidence retains its original
artifact identity and release tag in the aggregate attestation.

The generation IDs in `packaging/release-qualification-policy.json` are the
reviewed compatibility boundary. Increment a backend generation whenever its
implementation, build inputs, configuration identity, host interface or device
protocol changes in a way that could affect physical-hardware behaviour. A
generation change cannot inherit evidence. Unrelated networking, campaign,
logging or packaging changes need not invalidate unchanged backend evidence,
but the rebuilt candidate still has to pass CI, checksum, dependency, startup
and conformance checks. The schema-v1 tag-to-revision mappings exist only to
migrate specific historical reports; do not add a source merely to avoid a new
run.

Server cross-validation of a new node's first work units is additional
containment; it does not replace testing a changed backend generation on the
controlled hardware.

## Release engineer procedure

Create and publish a prerelease. Do not publish the tag as a full release:

```sh
tag=v0.8.4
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

Use the qualification script from the same tagged source. Run each changed
core-profile backend against that one downloaded archive; do not rebuild it
between runs. A first release of a generation therefore runs all three. The
default soak is ten minutes per fresh report. CPU qualification explicitly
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
  --backend-kind fpga --runtime-label protocol-v3-build-00020019-five-tile \
  --fpga qualification=uart:/dev/ttyUSB0,max-tiles=5 \
  --report "$package.fpga.qualification.json"
```

Inspect each fresh local report. Every run must finish with `status: pass` and
`qualification_state: hardware-conformance-tested`, name the same archive
digest, source revision, `core-linux-x86_64` profile and worker version, and
complete the default 600-second soak. The FPGA run must identify production
build `00020019` with its six-tile, 1,344-lane protocol-v3 capability and
five-tile runtime power limit. Treat any unexpected skip, warning or
configuration difference as a failed release check. On thinclient the limit is
mandatory: six active tiles can exceed the PCIe/card power envelope and reset
and unprogram the FPGA.

Aggregate the fresh reports and any compatible earlier reports. Pass fresh
reports as positional arguments. Pass inherited reports as
`--inherit SOURCE-TAG=REPORT`; the validator rejects a changed generation,
an inherited report whose source revision does not match the exact local Git
tag, an unapproved schema-v1 source mapping, a duplicate backend or a missing
backend. Ensure the source release tags are present in the local repository
before running the command. For example, this command carries CPU and CUDA
evidence forward while requiring a fresh FPGA report:

```sh
python3 scripts/validate-release-promotion.py aggregate \
  --policy packaging/release-qualification-policy.json \
  --archive "$package.tar.gz" \
  --tag "$tag" \
  --source-revision "$(git rev-parse --verify "refs/tags/${tag}^{commit}")" \
  --output "$package.release-qualification.json" \
  --inherit "v0.8.1=keysearcher-v0.8.1-linux-x86_64.cpu.qualification.json" \
  --inherit "v0.8.1=keysearcher-v0.8.1-linux-x86_64.cuda.qualification.json" \
  "$package.fpga.qualification.json"
```

Raw reports are local diagnostics for the release engineer and may contain
separate runtime labels. Do not upload them. The aggregate attestation contains
only the bounded evidence summary, source lineage and report digests. Upload it
to the prerelease, then promote from the default branch:

```sh
gh release upload "$tag" \
  "$package.release-qualification.json" --clobber

gh workflow run promote-release.yml --ref master -f tag="$tag"
```

The promotion workflow downloads the candidate and aggregate attestation and
refuses promotion unless their tag, archive digest, packaged source revision,
worker version and qualification policy agree. It checks out the fully
qualified tag ref and independently requires the packaged source revision to
match that tag's commit. It records the trusted
administrator's decision; it does not repeat the physical hardware tests.
Requalify only backend generations changed since their source reports. Keep the
source reports at least as long as a release attestation inherits them, because
their SHA-256 digests are the audit link. A rebuilt candidate always needs a new
aggregate attestation even when every backend generation is unchanged.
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
