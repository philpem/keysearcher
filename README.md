# keysearcher

Portable worker and reference code for the distributed CMD05 key search. It
contains the independent canonical transform, a runtime-target AVX2 CPU backend,
and the Linux worker that registers, benchmarks, leases work, reports candidates
and completes work through worker API v1.

The recovered nonlinear function is derived from `hacktv/src/eurocypher.c` at
commit `8784354` and is GPLv3 code. This repository is consequently GPLv3-or-later.

## Build and test

The Linux worker requires AVX2 and libcurl development headers. The portable
reference library continues to build on Windows; the network worker is disabled
there until the platform identity and credential-storage boundary is implemented.

On Debian or Ubuntu, install the worker dependency with:

```sh
sudo apt-get install libcurl4-openssl-dev
```

```sh
cmake -S . -B build -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

## Run a worker

The identity file contains a node UUID, executor UUID and bearer credential. It is
created mode `0600` and must remain private. Plain HTTP is rejected except for
localhost development.

```sh
./build/keysearcher_worker \
  --server https://search.example.org \
  --identity "$HOME/.local/state/keysearcher/identity"
```

Use `--register-only` when an administrator needs to mark a project-controlled
executor as trusted before it begins work. This milestone performs one benchmark
and at most one assignment per invocation; durable assignment checkpoints and the
continuous daemon loop belong to the recovery milestone.
