# keysearcher

Portable worker and reference code for the distributed CMD05 key search. The
initial milestone provides the canonical CMD05 transform, candidate verification
and fibre mapping as a small C++17 library. Network and optimized compute backends
will be added after the reference boundary is reviewed.

The recovered nonlinear function is derived from `hacktv/src/eurocypher.c` at
commit `8784354` and is GPLv3 code. This repository is consequently GPLv3-or-later.

## Build and test

```sh
cmake -S . -B build -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON
cmake --build build
ctest --test-dir build --output-on-failure
```
