# keysearcher

Portable worker and reference code for the distributed CMD05 key search. It
contains the independent canonical transform, a runtime-target AVX2 CPU backend,
and the Linux worker that registers, benchmarks, leases work, reports candidates
and completes work through worker API v1.

The planned automatic GPU discovery, multiple-FPGA configuration, provider ABI
and ELF/AppImage distribution model are maintained in the control-plane
repository's [worker execution specification](https://github.com/philpem/keysearcher-dash/blob/master/docs/worker-execution.md).

The recovered nonlinear function is derived from `hacktv/src/eurocypher.c` at
commit `8784354` and is GPLv3 code. This repository is consequently GPLv3-or-later.

## Build and test

The Linux worker requires AVX2, libcurl and SQLite development headers. The portable
reference library continues to build on Windows; the network worker is disabled
there until the platform identity and credential-storage boundary is implemented.

On Debian or Ubuntu, install the worker dependency with:

```sh
sudo apt-get install libcurl4-openssl-dev libsqlite3-dev
```

```sh
cmake -S . -B build -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

### CUDA engine

The optimized CUDA fibre engine and worker backend are an off-by-default build.
Configure the target architecture explicitly for release hardware; for example,
Ada Lovelace GPUs such as the RTX 4060 use compute capability 8.9:

```sh
cmake -S . -B build-cuda \
  -DKEYSEARCHER_BUILD_CUDA=ON \
  -DKEYSEARCHER_BUILD_WORKER=ON \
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
bounded caller-owned results. CUDA is statically linked in this revision but is
accessed through the same ABI query and generic host adapter that dynamically
loaded HIP and SYCL providers will use.

Use the same build's durable network worker with a state directory. It discovers
each usable CUDA device, identifies it by the CUDA UUID rather than enumeration
order, and gives it an independent executor database. CUDA searches report every
candidate and continue through the complete work unit; they do not stop after
the first key.

## Run a worker

In single-executor mode the state database contains the node UUID, executor UUID,
backend kind, bearer credential, current assignment checkpoint and pending
idempotency keys. A CPU identity cannot be reused for a CUDA or FPGA backend.
The database and its SQLite sidecars are created for owner-only access and must
remain private. Plain HTTP is rejected except for localhost development.

```sh
./build/keysearcher_worker \
  --server https://search.example.org \
  --state "$HOME/.local/state/keysearcher/worker.db" \
  --backend cpu --cpu-threads 4 --cpu-priority idle
```

`--cpu-threads` runs that many complete fibres in parallel. Candidate reports
and durable checkpoints remain ordered and single-threaded after each batch.
`--cpu-priority idle` applies Linux nice level 19 before creating search threads,
so the worker yields CPU time to normal-priority applications. Both options are
valid only with the CPU backend; their defaults are one thread and normal
priority.

To run CPU and every discovered CUDA device concurrently as executors belonging
to the same node, use an owner-only state directory:

```sh
mkdir -m 700 "$HOME/.local/state/keysearcher/node"
./build-cuda/keysearcher_worker \
  --server https://search.example.org \
  --state-dir "$HOME/.local/state/keysearcher/node" \
  --cpu-threads 4 --cpu-priority idle
```

The directory contains one fixed-format `node.identity` file and an independent
SQLite database for each executor. This lets executors run concurrently and
recover assignments independently without registering separate node UUIDs.
GPU discovery is permissive: a missing driver or a host with no CUDA device does
not stop the CPU executor. Use `--no-gpus` to disable discovery, repeated
`--gpu cuda-UUID` options to select named devices, or `--require-gpu` to make an
empty selection fatal. `--list-devices` prints stable IDs without registering a
node and does not require server or state arguments. The legacy `--backend`
option remains available for compatibility and treats selecting CUDA as an
explicit requirement.

The legacy `--state FILE` form remains CPU-only by default. On a single-GPU host,
`--backend cuda` retains the old one-GPU state-file mode. Multiple executors
require `--state-dir` so each can recover its own assignment.

Use `--register-only` when an administrator needs to mark a project-controlled
executor as trusted before it begins work. Each invocation performs one benchmark
and at most one assignment. If interrupted, the next invocation checks the server
and resumes the stored assignment at the next complete fibre boundary. Expired
assignments are still completed as useful late evidence.
