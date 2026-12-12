# Keysearcher engineering notes

- The portable reference implementation is authoritative for CMD05 candidate
  verification and canonical fibre arithmetic. Keep it independent of networking,
  CUDA and FPGA code.
- CPU, CUDA and FPGA search backends may optimize the algorithm, but must retain
  independent equivalence tests against the portable reference.
- Use C++17 and CMake 3.20 or newer. Linux x86-64 is required; Windows x86-64 CPU
  builds must remain possible. CUDA and FPGA support are optional build features.
- Treat seven-byte keys and eight-byte CMD05 outputs as binary values. Do not use
  strings for either representation.
- Build and test with `cmake -S . -B build -DKEYSEARCHER_WARNINGS_AS_ERRORS=ON`,
  `cmake --build build`, and `ctest --test-dir build --output-on-failure`.
