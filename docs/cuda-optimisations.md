# CUDA and bitsliced GPU optimisations

This document records the CUDA and shared bitsliced GPU optimisations
implemented on branch `perf/cuda-optimisations` (PR #97). It explains what
changed, how each change was measured, why the cipher output remains identical
to the portable CPU reference, and how the custom `LOP3` S-box resynthesiser
works for software engineers who have not worked with Boolean logic synthesis
before.

CMD05 runs 24 rounds numbered in reverse from round 23 down to round 0. Round 7
is the first round that produces a final target output byte, followed by rounds
6 to 0.

## Summary of results

All throughput measurements were collected on the test host `cheetah` (NVIDIA
GeForce RTX 4060, 24 streaming multiprocessors (SMs), Ada `sm_89`, CUDA 12.8)
using interleaved paired A/B runs (200,000,000 candidates per round after
thermal warmup). Throughput is reported in MH/s (million candidate evaluations
per second). Relative percentage gains below are the median of per-round paired
deltas `(candidate - baseline) / baseline`, while the absolute MH/s figures are
the medians of each binary's per-round rates, so the two can differ slightly
when GPU boost clocks drift across rounds.

- **Primary benchmark (`--fibre-bench 200000000`, 6 alternating rounds):**
  37.821 MH/s on `master` to 48.684 MH/s on `perf/cuda-optimisations`
  (**+28.89%** paired median delta, **+10.863 MH/s**).
- **Medium-fibre workload (`--fibre-search` at pair sums 100, 100, 100;
  100,000,000 candidates, 4 alternating rounds):** 37.577 MH/s to 47.382 MH/s
  (**+26.41%** paired median delta, **+9.805 MH/s**).
- **Multi-architecture resource usage (`sm_61`, `sm_75`, `sm_80`, `sm_86`, and
  `sm_89`):** zero local-memory or stack spills (`STACK:0 LOCAL:0`) on every
  architecture (248 registers on Pascal `sm_61`; 243 registers on Turing,
  Ampere, and Ada).
- **Reference boundary:** `src/cmd05.cpp`, `src/nlf.cpp`, and the portable HIP,
  SYCL, and Metal S-box tables in `src/gpu/bitslice_sbox_networks.inc` were not
  modified.

### Accepted commit timeline

Each accepted optimisation was verified for exact equivalence and committed
separately so the branch history shows the incremental progression:

| Commit | Change | Paired step delta | Running median (`--fibre-bench 200000000`) | `sm_89` registers / spills |
|---|---|---:|---:|---|
| `af64e9c` | Baseline (`master`) | — | 37.82 MH/s | 248 / 0 |
| `c654127` | SM-aligned wave-multiple launch sizing (`src/cuda/fibre_core.cu`) | +1.94% (+0.80 MH/s) | 38.59 MH/s | 248 / 0 |
| `e1a29ea` | Host-cached round-23 `h23` preparation for small group counts (`src/cuda/fibre_core.cu`) | +2.18% (+0.86 MH/s) | 39.37 MH/s | 248 / 0 |
| `0d617d6` | 16-clock circular nonlinear-function (NLF) fast-forward and unified round loop (`src/gpu/bitslice_core.hpp`) | +0.65% (+0.26 MH/s) | 39.56 MH/s | 246 / 0 |
| `dd020ef` | Defer rounds 6 to 0 for round-7 survivors (`src/cuda/fibre_core.cu`, `src/gpu/bitslice_core.hpp`) | +1.26% (+0.50 MH/s) | 40.10 MH/s | 251 / 0 |
| `c6a0aa4` | Pinned double-buffered host preparation overlapped with async CUDA stream (`src/cuda/fibre_core.cu`) | +0.16% benchmark / +2.10% medium fibres | 40.18 MH/s | 251 / 0 |
| `7e6a8af` | Compact native `LOP3` networks for S1–S4 and joint S5: 80 to 59 `LOP3` instructions/clock (`src/gpu/bitslice_composite_sbox_networks.inc`) | +21.36% (+8.65 MH/s) | 48.70 MH/s | 241 / 0 |
| `46ae849` | Fuse 8+6 retained-bit period tail into one 14-clock tail (`src/gpu/bitslice_core.hpp`) | +0.32% (+0.25 MH/s) | 48.86 MH/s | 246 / 0 |
| `eb2d020` | Fold `sbox5_feedback` into next head plane of register `B` (`src/gpu/bitslice_core.hpp`) | +0.26% (+0.10 MH/s) | 48.80 MH/s | 243 / 0 |
| `f81e050`, `bde80ea` | RAII stream teardown ordering, named launch counters, round-7 negative test, and maintainer comments | Maintenance | 48.68 MH/s | 243 / 0 |

### Rejected experiments

The following ideas were tested on the same RTX 4060 and discarded because they
regressed throughput or stayed within measurement noise:

- **4-clock NLF loop (-1.08%):** too short for NVIDIA's `ptxas` assembler to
  fuse consecutive Galois XOR feedback taps across clocks into single
  three-input XOR instructions (`LOP3(0x96)`; see
  [Boolean resynthesis for NVIDIA `LOP3.B32`](#boolean-resynthesis-for-nvidia-lop3b32)).
- **8-clock fast-forward after S-box shrink (-0.14%):** slower than the
  16-clock loop.
- **32-clock zero-rotation NLF loop (+0.01% to +0.06%):** reduced register
  count to 192, but the 52 KiB loop body overflowed Ada's 12 KiB per-scheduler
  L0 instruction cache and cancelled the instruction savings.
- **Higher-occupancy launch bounds (`__launch_bounds__(128, 3)` at -3.44%,
  `__launch_bounds__(64, 5)` at -3.69%):** both crossed Ada's 168-register
  per-scheduler cap and spilled 40 bytes to local stack memory.
- **Shared-memory padding `key_planes[128][57]` (-0.08%):** `key_planes` is
  read too rarely (about 958 times across roughly 32,736 NLF clocks) for bank
  conflicts to affect runtime.
- **10-input multiplexer absorption on S1–S4 (0 gates saved):** resynthesising
  over full 1,024-bit ($2^{10}$) truth tables confirmed that the two `0xCA`
  multiplexer input selects operate on disjoint register taps and do not
  collapse further into the 6-input S-box cores.

---

## Host-side and launch-pipeline optimisations

These four changes live in `src/cuda/fibre_core.cu` and address idle GPU time
around kernel execution rather than the inner NLF loop.

### 1. Wave-aligned launch sizing (`c654127`)

A CUDA GPU executes thread blocks in *waves* of size
`SM count × active blocks per SM`. Previously, `search_fibres()` launched a
fixed `1 << 22` (4,194,304) candidates per batch, which at 4,096 candidates per
block emitted 1,024 blocks.

On GPUs whose SM count is not a power of two, 1,024 leaves a partial final
wave where most of the GPU sits idle while waiting for the last few blocks:

- RTX 4060 (24 SMs × 2 blocks/SM = 48 blocks/wave): 1,024 = 21 × 48 + 16,
  leaving 32 of 48 block slots idle on wave 22 (roughly 3.0% loss).
- RTX 3070 (46 SMs, 92 blocks/wave): 1,024 = 11 × 92 + 12 (roughly 7.2% loss).
- RTX 3080 (68 SMs, 136 blocks/wave): 1,024 = 7 × 136 + 72 (roughly 5.9% loss).
- A100 (108 SMs, 216 blocks/wave): 1,024 = 4 × 216 + 160 (roughly 5.2% loss).

`choose_launch_block_count()` queries `cudaDevAttrMultiProcessorCount` and
`cudaOccupancyMaxActiveBlocksPerMultiprocessor()`, then rounds the batch size
to an exact multiple of `wave_blocks` (at least 32 full waves and at least
1,024 blocks, capped at `kWorkCapacity = 8192`). On the RTX 4060 this yielded
**+1.94%** (+0.80 MH/s).

### 2. Host-cached round-23 (`h23`) preparation (`e1a29ea`)

Every candidate in a canonical fibre shares the same three mirrored byte-pair
sums and centre byte, and therefore produces the exact same round-23 output
byte (`h23`). Previously, `fibre_prepare_kernel()` ran on the GPU before every
search launch to compute `h23` for each `FibreWork` record.

Although 1,024 scalar round-23 evaluations are tiny in total ALU work, they
launched as only `ceil(1024 / 256) = 4` thread blocks. While those 4 blocks
ran 26,784 scalar NLF clocks serially on 4 SMs (roughly 1.8 ms), every other SM
on the GPU sat idle — and interior batches usually belong to only 1–3 distinct
fibre groups, so the same `h23` byte was recomputed hundreds of times.

`HostBatchPreparer` keeps a single-entry `(group, h23)` cache and computes
`cmd05::first_round_output()` on the CPU when a batch contains up to 64 unique
groups, skipping `fibre_prepare_kernel()` completely. Batches with more than
64 distinct tiny groups (such as extreme corner fibres or narrow masks) still
fall back to `fibre_prepare_kernel()` on the GPU. On the RTX 4060 this gained
**+2.18%** (+0.86 MH/s).

### 3. Deferred round 6 to 0 verification (`dd020ef`)

Each thread evaluates 32 candidates in parallel, so a 32-thread warp holds
1,024 candidates. At round 7 (the first target-byte comparison), each
candidate survives with probability $1/256$. Across a warp, the probability
that *at least one* lane survives round 7 is:

$$1 - \left(\frac{255}{256}\right)^{1024} \approx 98.18\%$$

Under SIMT (Single Instruction, Multiple Threads) execution, **98.18% of warps
still executed round 6** (496 clocks) with roughly 28 of 32 threads masked off,
wasting about 1.5% of total warp clocks.

`fibre_bitslice_round7_kernel()` now stops immediately after round 7
(`BitsliceCore::bitslice_run_through_round7()`). Threads with any surviving
lane append compact 16-byte `Round7Survivor` records (`work_index`,
`local_candidate`, and the 8-byte post-round-7 state) to a 4 MiB device buffer
(capacity 262,144 entries, more than 360 standard deviations above the expected
131,072 survivors at maximum batch size). A fixed 128-block launch of
`fibre_verify_round7_survivors_kernel()` immediately follows on the same CUDA
stream to run scalar rounds 6 to 0 on the surviving candidates (about 1 in 256)
at full lane utilisation, taking less than 0.1% of batch time with no
intermediate host synchronisation.

If an adversarial target ever overflows `kRound7SurvivorCapacity`, the verifier
exits early and the host re-runs that batch using the inline full-round
`fibre_bitslice_search_kernel()` so no match can be missed. On the RTX 4060
this gained **+1.26%** (+0.50 MH/s).

### 4. Pinned double-buffered asynchronous host preparation (`c6a0aa4`)

`search_fibres()` now allocates two page-locked (`cudaHostAlloc`) `FibreWork`
buffers and a dedicated non-blocking `CudaStream`. While the GPU executes
batch $N$ from buffer slot `slot`, the CPU prepares batch $N+1$ (including any
host `h23` computations) into slot `slot ^ 1`.

GPU execution of batch $N+1$ still waits until `batch_callback` returns for
batch $N$, so duty-cycle pacing and graceful cancellation behave identically
to the synchronous loop. Each `PreparedBatch` snapshots `completed_groups`
when assembled so progress reporting never advances ahead of GPU completion,
and `CudaStream` is declared after the device and pinned host buffers so its
destructor drains in-flight work before any buffer is freed during stack
unwinding. On medium-sized fibres (about 1 million candidates each) where
several new `h23` values are computed per batch, this hid the CPU preparation
cost for **+2.10%** (+0.80 MH/s).

---

## Bitsliced NLF loop optimisations

These three changes live in `src/gpu/bitslice_core.hpp` and apply to the shared
32-candidate word-bitsliced NLF engine (see
[Background: bitslicing and `LOP3.B32`](#background-bitslicing-and-lop3b32) for
an introduction to bit-plane storage).

### 1. 16-clock circular fast-forward and unified round loop (`0d617d6`)

In circular linear-feedback shift register (LFSR) form, each clock advances a
compile-time `Head` index instead of shifting all 64 register planes.
Periodically, the planes are rotated back to canonical bit-0-at-index-0 order
so loops can branch back cleanly.

Previously, `bitslice_nlf_run()` stepped through every 62-clock output period
as seven 8-clock blocks plus a 6-clock tail — even during the discarded prefix
of long rounds (rounds 22 and 21 run 12,896 clocks, of which the first 12,400
clocks produce output bits that are shifted out and never returned). Because
every valid CMD05 mode has `output_bits` divisible by 8, the discarded prefix
`(output_bits - 8) * 62` is always an exact multiple of 16 clocks (0 for mode
`0x00` with 8 output bits, 12,400 = 775 × 16 for mode `0x04` with 208 output
bits, and 26,288 = 1,643 × 16 for mode `0xE1` with 432 output bits).

Advancing the discarded prefix in 16-clock circular blocks
(`bitslice_nlf_sixteen_clocks_circular`) removes all intermediate period tails
and lets `ptxas` fuse more consecutive Galois XOR taps into three-input
`LOP3(0x96)` instructions while staying inside Ada's instruction-cache budget.
Marking the round loop `KEYSEARCHER_GPU_NO_UNROLL` ensures only one copy of
`bitslice_nlf_run()` is emitted in the binary. Measured gain: **+0.65%**
(+0.26 MH/s, registers reduced from 248 to 246).

### 2. Fused 14-clock period tail (`46ae849`)

For the final 8 retained output bits of each round (each 62 clocks long),
three 16-clock blocks cover 48 clocks, leaving 14 clocks. Replacing the
remaining 8-clock plus 6-clock pair with a single 14-clock tail
(`bitslice_nlf_fourteen_clocks_tail`) removes the intermediate 8-clock
rotation and lets `ptxas` fuse XORs across clocks 48–61. Canonicalising after
14 clocks (`new[i] = old[(i + 14) & 31]`) factors into two disjoint 16-cycles
because $\gcd(14, 32) = 2$, so each cycle can be rotated in place using a
single temporary register instead of copying all 32 planes. Measured gain:
**+0.32%** (+0.25 MH/s).

### 3. Folding `sbox5_feedback` into register `B` (`eb2d020`)

In `bitslice_nlf_clock_circular()`, logical bit 0 of register `B` is never
read by S-boxes 1–4; its sole consumer is the next clock's
`feedback_b = b[0] ^ sbox5_feedback`. Furthermore, bit 0 is 1 in both Galois
`B` polynomials (`0x82608EDB` and `0x87E117C3`), and `BitslicedNlfState`
starts with `sbox5_feedback == 0`, so `state->b[0]` already equals clock 0's
`feedback_b`.

Folding `sbox5_feedback` directly into the next head plane:

```cpp
state->b[(Head + 1) & 31] ^= feedback_b ^ sbox5_feedback;
```

eliminates the `sbox5_feedback` field from `BitslicedNlfState` completely and
leaves `state->b[Head]` already holding `feedback_b` (the new logical bit 31)
without a separate write. On `sm_89` this reduced register usage from 246 to
243 and gained **+0.26%** (+0.10 MH/s).

---

## Boolean resynthesis for NVIDIA `LOP3.B32`

The largest single gain (**+21.36%**, **+8.65 MH/s** on the RTX 4060) came from
replacing the 80-instruction S-box networks in
`src/gpu/bitslice_composite_sbox_networks.inc` with equivalent 59-instruction
networks tailored to NVIDIA's `LOP3.B32` instruction. This section explains the
technique from scratch.

### Background: bitslicing and `LOP3.B32`

In a scalar CPU implementation (`src/nlf.cpp`), each of CMD05's S-boxes is a
6-input lookup table (LUT) stored in a `uint64_t`: you pack 6 single-bit values
into a 6-bit index `0..63` and extract bit `index` of the constant.

In the GPU bitsliced kernel, a single CUDA thread evaluates **32 candidates
simultaneously**. Instead of holding one 6-bit index per candidate, each wire
is a `uint32_t` (a *bit-plane*) where bit `k` holds that wire's 0 or 1 value
for candidate `k`. You cannot index an array with 32 different indices at once
in one instruction, so the lookup table is evaluated as a *Boolean circuit* of
bitwise instructions applied across all 32 lanes in parallel.

On NVIDIA GPUs (Maxwell `sm_50` through Ada `sm_89` and later), the hardware
provides a dedicated instruction, `LOP3.B32 dst, a, b, c, imm8`, which takes
three 32-bit registers and an 8-bit truth table `imm8` and computes **any**
3-input Boolean function bit-by-bit in one instruction. For example:

- `imm8 = 0xCA` computes `a ? b : c` (a 2:1 multiplexer) in one instruction.
- `imm8 = 0x96` computes `a ^ b ^ c` (a 3-input XOR) in one instruction.
- `imm8 = 0xE8` computes the 3-input majority (full-adder carry) in one
  instruction.

Every one of the 256 possible 3-input functions has the **exact same cost** on
NVIDIA hardware: one instruction. The goal of `LOP3` resynthesis is therefore
to find the **shortest sequence of `LOP3` gates** whose output matches a given
6-input truth table on every single one of its 64 possible inputs.

### Representing every wire as a single `uint64_t`

Because a 6-input S-box has only $2^6 = 64$ possible input combinations
(`0..63`), the complete behaviour of *any* wire in a 6-input circuit can be
stored in one `uint64_t`: bit `i` of the `uint64_t` is the wire's output when
the 6 input bits equal the binary digits of `i`.

The six external inputs to the circuit (called *primary inputs*) are fixed
64-bit constants:

```cpp
// Bit i of kPrimaryInputs[v] equals (i >> v) & 1 (comments list bits 0..63, LSB first).
constexpr uint64_t kPrimaryInputs[6] = {
    0xAAAAAAAAAAAAAAAAULL, // input 0: 01010101...
    0xCCCCCCCCCCCCCCCCULL, // input 1: 00110011...
    0xF0F0F0F0F0F0F0F0ULL, // input 2: 00001111...
    0xFF00FF00FF00FF00ULL, // input 3: 8 zeros, 8 ones, ...
    0xFFFF0000FFFF0000ULL, // input 4: 16 zeros, 16 ones, ...
    0xFFFFFFFF00000000ULL, // input 5: 32 zeros, 32 ones
};
```

Applying `LOP3(a, b, c, imm8)` to three `uint64_t` truth tables evaluates that
gate across **all 64 inputs simultaneously** in a few CPU bitwise instructions.
A circuit is mathematically equivalent to S-box `S` if and only if its output
wire's `uint64_t` equals `S`'s 64-bit constant from `src/nlf.cpp`.

### The four ideas behind the resynthesiser

You do not need an industrial Boolean satisfiability (SAT) solver to shrink
6-input `LOP3` circuits from 12–13 gates down to 8–9 gates. Four ideas combine
to make a fast, exact search in roughly 900 lines of standalone C++17 code
(about 1,130 lines with explanatory comments, listed in full in the appendix
below):

#### 1. Observability don't-cares (care masks)

Suppose you want to rewrite an internal gate `G` in a working circuit without
changing the circuit's final output (its *primary output*). Often, on some of
the 64 input patterns, downstream gates ignore `G` (for instance, `G` feeds
into a multiplexer whose select bit chooses the other input). On those input
patterns, `G`'s value does not affect the output — they are *don't-care*
inputs.

Computing the exact 64-bit `care` mask for gate `G` takes one forward pass:
invert all 64 bits of `G` (`v[G] = ~v[G]`), re-evaluate the gates after `G`,
and XOR the resulting output with the true output. Bit `i` of `care` is `1` if
and only if changing `G` on input `i` changes at least one primary output. Any
replacement for `G` that agrees with `G` wherever `care` has a `1` bit is
guaranteed to preserve the exact circuit output.

#### 2. Exact 1-gate `LOP3` check in $O(1)$ bitwise operations

Given three candidate input wires `(a, b, c)` and a target `(val, care)`, when
can a single `LOP3(a, b, c, imm8)` reproduce `val` on every `1` bit of `care`?

The three wires `(a, b, c)` partition the 64 input patterns into 8 disjoint
buckets (called *minterms*), one for each 3-bit combination `(a, b, c)` from
`000` to `111`:

- `bucket[0] = ~a & ~b & ~c`
- `bucket[1] = ~a & ~b &  c`
- ...
- `bucket[7] =  a &  b &  c`

A single `LOP3` outputs one fixed bit (`0` or `1`, namely bit `k` of `imm8`)
for every input pattern in `bucket[k]`. Therefore, a valid `imm8` exists **if
and only if** no bucket requires both a `0` and a `1` (ignoring don't-care bits
where `care` is `0`):

- If `(val & care & bucket[k]) != 0` and `(~val & care & bucket[k]) != 0`:
  **impossible** — return `false`.
- Otherwise, if `(val & care & bucket[k]) != 0`, set bit `k` of `imm8` to `1`.

That checks exact 1-gate realisability and extracts `imm8` in roughly 15 CPU
instructions.

#### 3. Exact 2-gate completion solver (oracle)

In synthesis terminology, an *oracle* is an exact checker function that returns
a valid replacement whenever one exists. Suppose we remove a small subcircuit
of 3 (or more) gates and want to know whether *any* 2 gates — `g1 = LOP3(u, v,
w, imm1)` followed by `g2 = LOP3(a, b, g1, imm2)` — can replace it using the
remaining wires.

Pick any pair `(a, b)` of available wires. Together they partition the 64
inputs into 4 equivalence classes: `~a & ~b`, `~a & b`, `a & ~b`, and `a & b`:

- On any class where `(val, care)` is already constant (all `0` or all `1`),
  `g2` does not need `g1` at all, so `g1` is *don't-care* on that class.
- On each remaining class where `(val, care)` takes both `0` and `1`, `g1` must
  separate the `0`s from the `1`s, which means `g1` must equal either `val` or
  `~val` on that class.

For each of the at most 4 non-constant classes, `g1` can match either `val`
(uninverted) or `~val` (inverted). Because flipping every class at once merely
inverts `g1` globally — which `g2` absorbs by swapping bits in `imm2` — we can
fix the first non-constant class to `val`, leaving at most $2^{4-1} = 8$ sign
combinations for `(g1_val, g1_care)`. For each combination, we run the 1-gate
check over all triples `(u, v, w)` of available wires. Whenever one matches, we
have an exact 2-gate replacement that strictly shrinks the circuit.

#### 4. Escaping local minima and sharing gates across S-box 5

Three practical ingredients turn those exact checkers into an effective
minimiser:

- **Maximum Fanout-Free Cone (MFFC):** A wire's *fanout* is the number of
  downstream gates or outputs that read it, and a gate's *cone* is the upstream
  subgraph of gates that feed it. For any gate `W`, its MFFC is the set of
  upstream gates whose outputs are used *only* to compute `W` (never read by
  any other branch or primary output). Removing `W`'s MFFC and replacing `W`
  with 2 gates saves `|MFFC| - 2` gates (where `|MFFC|` is the number of gates
  in the cone).
- **Random Shannon-tree seeding:** The old S4 network was stuck at 12 gates
  because intermediate wires fanned out to multiple consumers, leaving almost
  no gate with `|MFFC| >= 3`. Any 6-input function decomposes directly by
  *Shannon expansion* — splitting on 3 chosen input variables one by one with
  `if/else` multiplexers — into a 15-gate binary tree (8 three-input leaf LUTs
  for the remaining 3 variables, merged by 7 multiplexers) whose root has
  `|MFFC| = 15`. Starting each worker thread from random Shannon trees gave the
  3-for-2 replacement pass (replacing cones of 3 or more gates with 2) wide-open
  cones to collapse and brought S1 down to 8 gates and S2–S4 down to 9 gates.
- **Neutral moves and joint 2-output synthesis for S5:** Between greedy shrink
  passes, the search applies random equivalence-preserving 1-for-1 and 2-for-2
  rewrites (and occasionally duplicates a multi-fanout gate for one consumer so
  an MFFC can grow). For S-box 5, we first minimised the output function
  (`kSbox5Output`, from 13 gates to 9) and the feedback function
  (`kSbox5Feedback`, from 12 gates to 8) independently, combined both into one
  2-output network, and ran the same search with `care` unioned across both
  outputs (`care = care_out | care_fb`). Because both outputs share all 6
  inputs, the resynthesiser reused intermediate gates across both cones and
  dropped S5 from `13 + 12 = 25` gates to **16 gates**.

### Resulting S-box gate counts

In CMD05's NLF, S1–S4 each take 10 raw inputs and use two `0xCA` multiplexer
instructions (2 selects) to narrow them to 6 inputs for the 6-input core,
whereas S5 takes 6 inputs directly and produces two outputs:

| S-box | Reference constant (`src/nlf.cpp`) | Previous CUDA (`LOP3`s) | New CUDA (`LOP3`s) | Saved / clock |
|---|---|---:|---:|---:|
| S1 (2 selects + core) | `0xDE21F58480BF0B76ULL` | 12 (2 + 10) | **10** (2 + 8) | -2 |
| S2 (2 selects + core) | `0x4E8D36B867946279ULL` | 14 (2 + 12) | **11** (2 + 9) | -3 |
| S3 (2 selects + core) | `0xD089BE5A3DCB5027ULL` | 15 (2 + 13) | **11** (2 + 9) | -4 |
| S4 (2 selects + core) | `0xC731CE5272B806CFULL` | 14 (2 + 12) | **11** (2 + 9) | -3 |
| S5 (`output` + `feedback`, joint) | `0xBF7CC80120916E7FULL`, `0x89F16F487662067EULL` | 25 (13 + 12) | **16** | -9 |
| **Total** | — | **80** | **59** | **-21** |

Portable backends (HIP, SYCL, and Metal) set `kTernaryIsNative = false` and
continue to compile `src/gpu/bitslice_sbox_networks.inc` unchanged, because
arbitrary 3-input truth tables do not map to a single uniform-cost instruction
on those targets.

---

## Verification and equivalence proof

Because every S-box is a pure combinational function over a small finite input
space, equivalence to the CPU reference is proven exhaustively rather than
statistically:

1. **Exhaustive S-box truth-table tests (`tests/gpu_bitslice_tests.cpp`):**
   - Evaluates every one of the $2^{10} = 1,024$ raw input combinations for
     each of `bitslice_composite_sbox1` through `bitslice_composite_sbox4` and
     compares the output bit-for-bit against the exact reference constants from
     `src/nlf.cpp`.
   - Evaluates every one of the $2^6 = 64$ input combinations for both outputs
     of `bitslice_composite_sbox5` against `src/nlf.cpp`.
   - Tests the full 24-round bitsliced transform (`PortableCompositeCore`,
     `PortableExplicitSelectCore`, `PortableCompactRoundCore`, and
     plane-major storage) and both positive and negative round-7 split checks
     against `keysearcher::cmd05::transform()`.
2. **Full-output GPU differential validation:**
   `keysearcher_cuda_fibre --bitslice-fibre-validate 1048576` compared
   **1,048,576 complete 8-byte (64-bit) outputs** across 8 spaced interior
   fibre ranges against the independent scalar GPU implementation with
   **0 mismatches**.
3. **Contract and worker self-tests:**
   - All 42 CTest targets (`ctest --output-on-failure`) passed with
     `-DKEYSEARCHER_WARNINGS_AS_ERRORS=ON` and
     `-DCMAKE_CUDA_ARCHITECTURES="61;75;80;86;89"`.
   - `keysearcher_worker --self-test` passed startup diagnostics and the
     randomised 16,777,216-candidate maximum-workload diagnostic on the RTX
     4060.

---

## Appendix: human-readable resynthesiser source code

The standalone C++17 program below reproduces the S-box resynthesis for S1–S4
and joint S5. It has no external dependencies beyond the C++17 standard library
and POSIX threads.

### Building and running

Save the listing below as `lut3_resynthesiser.cpp`, compile with optimisation
enabled, and run it on a multi-core CPU:

```sh
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Werror -pthread \
    lut3_resynthesiser.cpp -o lut3_resynthesiser
./lut3_resynthesiser
```

With the default time budgets (8 seconds each for S1–S3 and the two single S5
outputs, 10 seconds for S4, and 20 seconds for joint S5), the program runs for
70 seconds in total; on a 6-core / 12-thread CPU, that budget reliably finds
the 8-, 9-, and 16-gate networks ready for
`src/gpu/bitslice_composite_sbox_networks.inc`. Because the search uses
randomised Shannon seeds, exact gate expressions vary across runs, though the
achieved gate counts are reproducible.

### Listing (`lut3_resynthesiser.cpp`)

```cpp
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Standalone multi-threaded 3-LUT (NVIDIA LOP3) Boolean resynthesiser for
// CMD05's 6-input S-boxes (single-output S1–S4 and joint 2-output S5).
//
// Core representation:
//   A 6-input Boolean function has 2^6 = 64 input combinations, so any wire's
//   complete truth table fits inside a single uint64_t. Bit i (0..63) gives
//   the wire's output when the six primary inputs equal the binary bits of i.
//
// Optimisation pipeline:
//   1. Seed each worker thread from a random Shannon decomposition tree so the
//      search does not get trapped by shared-fanout local minima.
//   2. Compute exact 64-bit Observability Don't-Care (ODC) care masks.
//   3. Apply exact greedy shrinking passes: 1-for-0 elimination, 2-for-1
//      fanout-1 absorption, and 3-for-2 MFFC replacement via an exact 2-gate
//      completion oracle.
//   4. Perturb stuck networks with equivalence-preserving 1-for-1, 2-for-2,
//      and fanout-duplication escape moves, then repeat greedy shrinking.
//   5. For S5, merge both cones into one 2-output DAG so intermediate gates
//      are shared across kSbox5Output and kSbox5Feedback.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// ============================================================================
// Truth-table arithmetic and exact 1-gate LOP3 oracle
// ============================================================================

using TruthTable = std::uint64_t;
using LutImm8 = std::uint8_t;

constexpr int kNumPrimaryInputs = 6;

// Complete 64-bit truth tables of the six primary input variables.
// Bit i of kPrimaryInputs[v] equals ((i >> v) & 1).
constexpr std::array<TruthTable, kNumPrimaryInputs> kPrimaryInputs = {
    0xAAAAAAAAAAAAAAAAULL, // input0: alternates every 1 bit
    0xCCCCCCCCCCCCCCCCULL, // input1: alternates every 2 bits
    0xF0F0F0F0F0F0F0F0ULL, // input2: alternates every 4 bits
    0xFF00FF00FF00FF00ULL, // input3: alternates every 8 bits
    0xFFFF0000FFFF0000ULL, // input4: alternates every 16 bits
    0xFFFFFFFF00000000ULL, // input5: lower 32 zeros, upper 32 ones
};

// Authoritative CMD05 S-box truth tables copied verbatim from src/nlf.cpp.
// Every candidate circuit is verified directly against these constants.
constexpr TruthTable kSbox1 = 0xDE21F58480BF0B76ULL;
constexpr TruthTable kSbox2 = 0x4E8D36B867946279ULL;
constexpr TruthTable kSbox3 = 0xD089BE5A3DCB5027ULL;
constexpr TruthTable kSbox4 = 0xC731CE5272B806CFULL;
constexpr TruthTable kSbox5Output = 0xBF7CC80120916E7FULL;
constexpr TruthTable kSbox5Feedback = 0x89F16F487662067EULL;

// Evaluate one 3-input LOP3 gate across all 64 input patterns in parallel.
// Input ordering (in2, in1, in0) and bit weights (in2=4, in1=2, in0=1) match
// NVIDIA's LOP3.B32 instruction and BitsliceCore::ternary<imm>(in2, in1, in0).
// Each of the 8 bits of `imm` enables the corresponding 3-variable minterm,
// so summing all enabled minterms reproduces the exact 64-bit output wire.
TruthTable evaluate_lop3(TruthTable in2, TruthTable in1, TruthTable in0,
                         LutImm8 imm)
{
    TruthTable result = 0;
    if (imm & 0x01U) result |= (~in2 & ~in1 & ~in0);
    if (imm & 0x02U) result |= (~in2 & ~in1 &  in0);
    if (imm & 0x04U) result |= (~in2 &  in1 & ~in0);
    if (imm & 0x08U) result |= (~in2 &  in1 &  in0);
    if (imm & 0x10U) result |= ( in2 & ~in1 & ~in0);
    if (imm & 0x20U) result |= ( in2 & ~in1 &  in0);
    if (imm & 0x40U) result |= ( in2 &  in1 & ~in0);
    if (imm & 0x80U) result |= ( in2 &  in1 &  in0);
    return result;
}

// Exact 1-gate LOP3 oracle.
// Returns true iff some 8-bit truth table `imm` makes LOP3(in2, in1, in0, imm)
// agree with `target_value` on every input bit where `care_mask` is 1.
//
// Why this is exact:
//   The three inputs partition the 64 input patterns into 8 disjoint buckets
//   (minterms 000..111). One LOP3 gate must emit a single constant bit (0 or 1)
//   for every pattern in the same bucket. Therefore a solution exists iff no
//   bucket requires both a 0 and a 1 (ignoring don't-care bits).
bool fits_in_one_lop3(TruthTable in2, TruthTable in1, TruthTable in0,
                      TruthTable target_value, TruthTable care_mask,
                      LutImm8& imm_out)
{
    const TruthTable must_be_one = target_value & care_mask;
    const TruthTable must_be_zero = (~target_value) & care_mask;

    // Precompute the 4 pairwise products so all 8 minterms take 12 AND ops.
    const TruthTable n2 = ~in2;
    const TruthTable n1 = ~in1;
    const TruthTable n0 = ~in0;
    const TruthTable p00 = n2 & n1;
    const TruthTable p01 = n2 & in1;
    const TruthTable p10 = in2 & n1;
    const TruthTable p11 = in2 & in1;
    const TruthTable minterms[8] = {
        p00 & n0, p00 & in0, p01 & n0, p01 & in0,
        p10 & n0, p10 & in0, p11 & n0, p11 & in0,
    };

    LutImm8 imm = 0;
    for (int bit = 0; bit < 8; ++bit) {
        const bool needs_one = (must_be_one & minterms[bit]) != 0;
        const bool needs_zero = (must_be_zero & minterms[bit]) != 0;
        if (needs_one && needs_zero) {
            return false; // Conflict: this minterm requires both 0 and 1 on care bits.
        }
        if (needs_one) {
            imm = static_cast<LutImm8>(imm | (1U << bit));
        }
    }
    imm_out = imm;
    return true;
}

// ============================================================================
// Circuit DAG representation, care masks, and topological maintenance
// ============================================================================

struct Gate {
    // Unified node numbering:
    //   0..5      -> primary inputs input0..input5
    //   6 + g     -> output of Circuit::gates[g]
    int inputs[3] = {0, 0, 0};
    LutImm8 imm = 0;
};

// Directed acyclic graph (DAG) of 3-input LOP3 gates stored in topological
// order (every gate's inputs have indices strictly smaller than its own id).
struct Circuit {
    std::vector<Gate> gates;
    std::vector<int> outputs;          // Node index for each primary output.
    std::vector<TruthTable> targets;   // Required truth table per output.

    // Evaluate all wires in one forward sweep (primary inputs then gates).
    std::vector<TruthTable> evaluate_all() const
    {
        std::vector<TruthTable> values(kNumPrimaryInputs + gates.size());
        for (int i = 0; i < kNumPrimaryInputs; ++i) {
            values[static_cast<std::size_t>(i)] = kPrimaryInputs[static_cast<std::size_t>(i)];
        }
        for (std::size_t g = 0; g < gates.size(); ++g) {
            const Gate& gate = gates[g];
            values[kNumPrimaryInputs + g] = evaluate_lop3(
                values[static_cast<std::size_t>(gate.inputs[0])],
                values[static_cast<std::size_t>(gate.inputs[1])],
                values[static_cast<std::size_t>(gate.inputs[2])],
                gate.imm);
        }
        return values;
    }

    // Exhaustively verify every primary output across all 64 input patterns.
    bool matches_targets() const
    {
        const std::vector<TruthTable> values = evaluate_all();
        for (std::size_t o = 0; o < outputs.size(); ++o) {
            if (values[static_cast<std::size_t>(outputs[o])] != targets[o]) {
                return false;
            }
        }
        return true;
    }

    // Remove gates that no longer reach any primary output and compact indices.
    // Walking backwards from the last gate marks every reachable ancestor in
    // one linear pass because `gates` is maintained in topological order.
    void prune_dead_gates()
    {
        const int num_gates = static_cast<int>(gates.size());
        std::vector<bool> reachable(static_cast<std::size_t>(kNumPrimaryInputs + num_gates), false);
        for (int out : outputs) {
            reachable[static_cast<std::size_t>(out)] = true;
        }
        for (int g = num_gates - 1; g >= 0; --g) {
            if (reachable[static_cast<std::size_t>(kNumPrimaryInputs + g)]) {
                for (int k = 0; k < 3; ++k) {
                    reachable[static_cast<std::size_t>(gates[static_cast<std::size_t>(g)].inputs[k])] = true;
                }
            }
        }

        // Build old-to-new node index map and rewrite surviving gate fanins.
        std::vector<int> remap(static_cast<std::size_t>(kNumPrimaryInputs + num_gates), -1);
        for (int i = 0; i < kNumPrimaryInputs; ++i) {
            remap[static_cast<std::size_t>(i)] = i;
        }
        std::vector<Gate> compacted;
        compacted.reserve(gates.size());
        for (int g = 0; g < num_gates; ++g) {
            if (!reachable[static_cast<std::size_t>(kNumPrimaryInputs + g)]) {
                continue;
            }
            Gate updated = gates[static_cast<std::size_t>(g)];
            for (int k = 0; k < 3; ++k) {
                updated.inputs[k] = remap[static_cast<std::size_t>(updated.inputs[k])];
            }
            remap[static_cast<std::size_t>(kNumPrimaryInputs + g)] =
                kNumPrimaryInputs + static_cast<int>(compacted.size());
            compacted.push_back(updated);
        }
        for (int& out : outputs) {
            out = remap[static_cast<std::size_t>(out)];
        }
        gates = std::move(compacted);
    }

    // Mark every node that depends directly or transitively on `node_id` (its
    // Transitive Fanout, or TFO). Excluding TFO(node_id) when selecting new
    // inputs for `node_id` guarantees the rewritten circuit remains acyclic.
    std::vector<bool> transitive_fanout(int node_id) const
    {
        const std::size_t total_nodes = kNumPrimaryInputs + gates.size();
        std::vector<bool> in_tfo(total_nodes, false);
        in_tfo[static_cast<std::size_t>(node_id)] = true;
        for (std::size_t g = 0; g < gates.size(); ++g) {
            const Gate& gate = gates[g];
            if (in_tfo[static_cast<std::size_t>(gate.inputs[0])] ||
                in_tfo[static_cast<std::size_t>(gate.inputs[1])] ||
                in_tfo[static_cast<std::size_t>(gate.inputs[2])]) {
                in_tfo[kNumPrimaryInputs + g] = true;
            }
        }
        return in_tfo;
    }

    // Compute the exact 64-bit Observability Don't-Care (care) mask of `node_id`:
    // bit i is 1 iff flipping `node_id` on input pattern i changes at least one
    // primary output. Any replacement wire matching `base_values[node_id]` on
    // all 1 bits of `care` is guaranteed not to alter any primary output.
    //
    // In a multi-output circuit (joint S5), OR-ing the XOR deltas across all
    // primary outputs preserves both kSbox5Output and kSbox5Feedback simultaneously.
    TruthTable compute_care_mask(int node_id,
                                 const std::vector<TruthTable>& base_values) const
    {
        std::vector<TruthTable> perturbed = base_values;
        perturbed[static_cast<std::size_t>(node_id)] =
            ~perturbed[static_cast<std::size_t>(node_id)];
        for (std::size_t g = 0; g < gates.size(); ++g) {
            const int current_id = kNumPrimaryInputs + static_cast<int>(g);
            if (current_id <= node_id) {
                continue; // Upstream gates cannot depend on `node_id`.
            }
            const Gate& gate = gates[g];
            perturbed[static_cast<std::size_t>(current_id)] = evaluate_lop3(
                perturbed[static_cast<std::size_t>(gate.inputs[0])],
                perturbed[static_cast<std::size_t>(gate.inputs[1])],
                perturbed[static_cast<std::size_t>(gate.inputs[2])],
                gate.imm);
        }
        TruthTable care = 0;
        for (int out : outputs) {
            care |= perturbed[static_cast<std::size_t>(out)] ^
                    base_values[static_cast<std::size_t>(out)];
        }
        return care;
    }

    // Restore topological gate ordering via depth-first post-order traversal
    // after a rewrite introduces a forward reference. Returns false on a cycle.
    bool reorder_topological()
    {
        const int num_gates = static_cast<int>(gates.size());
        // 0 = unvisited, 1 = on current DFS stack (ancestor), 2 = finished.
        std::vector<int> visit_state(static_cast<std::size_t>(num_gates), 0);
        std::vector<int> order;
        order.reserve(gates.size());

        struct Dfs {
            const std::vector<Gate>& gates;
            std::vector<int>& state;
            std::vector<int>& order;

            bool visit(int g)
            {
                state[static_cast<std::size_t>(g)] = 1;
                for (int k = 0; k < 3; ++k) {
                    const int input_id = gates[static_cast<std::size_t>(g)].inputs[k];
                    if (input_id >= kNumPrimaryInputs) {
                        const int parent_gate = input_id - kNumPrimaryInputs;
                        if (state[static_cast<std::size_t>(parent_gate)] == 1) {
                            return false; // Back-edge indicates a cycle.
                        }
                        if (state[static_cast<std::size_t>(parent_gate)] == 0 &&
                            !visit(parent_gate)) {
                            return false;
                        }
                    }
                }
                state[static_cast<std::size_t>(g)] = 2;
                order.push_back(g);
                return true;
            }
        } dfs{gates, visit_state, order};

        for (int g = 0; g < num_gates; ++g) {
            if (visit_state[static_cast<std::size_t>(g)] == 0 && !dfs.visit(g)) {
                return false;
            }
        }

        // Remap every gate and output reference to the new sorted indices.
        std::vector<int> remap(static_cast<std::size_t>(kNumPrimaryInputs + num_gates), -1);
        for (int i = 0; i < kNumPrimaryInputs; ++i) {
            remap[static_cast<std::size_t>(i)] = i;
        }
        std::vector<Gate> sorted;
        sorted.reserve(gates.size());
        for (int old_g : order) {
            remap[static_cast<std::size_t>(kNumPrimaryInputs + old_g)] =
                kNumPrimaryInputs + static_cast<int>(sorted.size());
            sorted.push_back(gates[static_cast<std::size_t>(old_g)]);
        }
        for (Gate& gate : sorted) {
            for (int k = 0; k < 3; ++k) {
                gate.inputs[k] = remap[static_cast<std::size_t>(gate.inputs[k])];
            }
        }
        for (int& out : outputs) {
            out = remap[static_cast<std::size_t>(out)];
        }
        gates = std::move(sorted);
        return true;
    }
};

// ============================================================================
// Seeding and cone analysis (Shannon decomposition trees and MFFC)
// ============================================================================

// Build a valid 15-gate Shannon decomposition tree for a 6-input target under a
// random permutation of the six inputs:
//   - 8 three-input leaf LUTs over (perm[0], perm[1], perm[2]), one per
//     cofactor of (perm[3], perm[4], perm[5]);
//   - 7 two-to-one multiplexers (imm8 = 0xCA) combining the 8 leaves.
//
// Because every internal gate in a tree has fanout 1, the root starts with
// MFFC size 15, letting greedy resynthesis escape shared-fanout local minima.
Circuit build_random_shannon_seed(TruthTable target, std::mt19937_64& rng)
{
    std::array<int, kNumPrimaryInputs> perm = {0, 1, 2, 3, 4, 5};
    std::shuffle(perm.begin(), perm.end(), rng);

    Circuit circuit;
    circuit.targets = {target};

    // Level 0: eight 3-input LUTs over (perm[0], perm[1], perm[2]), one per
    // cofactor of (perm[3], perm[4], perm[5]). For each assignment to the
    // upper three variables, `care` selects the 8 matching input rows;
    // fits_in_one_lop3() is guaranteed to succeed because only 3 variables
    // vary inside those 8 rows.
    int leaves[8];
    for (int upper = 0; upper < 8; ++upper) {
        TruthTable care = ~TruthTable{0};
        for (int b = 0; b < 3; ++b) {
            const TruthTable var_tt = kPrimaryInputs[static_cast<std::size_t>(perm[3 + b])];
            care &= ((upper >> b) & 1) ? var_tt : ~var_tt;
        }
        LutImm8 imm = 0;
        fits_in_one_lop3(
            kPrimaryInputs[static_cast<std::size_t>(perm[0])],
            kPrimaryInputs[static_cast<std::size_t>(perm[1])],
            kPrimaryInputs[static_cast<std::size_t>(perm[2])],
            target, care, imm);
        leaves[upper] = kNumPrimaryInputs + static_cast<int>(circuit.gates.size());
        circuit.gates.push_back({{perm[0], perm[1], perm[2]}, imm});
    }

    // Levels 1..3: binary multiplexer tree selecting on perm[3], perm[4], then
    // perm[5]. Truth table 0xCA implements `select ? when_one : when_zero`,
    // matching BitsliceCore::bitslice_select().
    int level1[4];
    for (int i = 0; i < 4; ++i) {
        level1[i] = kNumPrimaryInputs + static_cast<int>(circuit.gates.size());
        circuit.gates.push_back({{perm[3], leaves[2 * i + 1], leaves[2 * i]}, 0xCA});
    }
    int level2[2];
    for (int i = 0; i < 2; ++i) {
        level2[i] = kNumPrimaryInputs + static_cast<int>(circuit.gates.size());
        circuit.gates.push_back({{perm[4], level1[2 * i + 1], level1[2 * i]}, 0xCA});
    }
    const int root = kNumPrimaryInputs + static_cast<int>(circuit.gates.size());
    circuit.gates.push_back({{perm[5], level2[1], level2[0]}, 0xCA});
    circuit.outputs = {root};
    circuit.prune_dead_gates();
    return circuit;
}

// Merge two single-output circuits into one multi-output circuit over the same
// 6 primary inputs. Shifting the second circuit's gate indices keeps both cones
// disjoint initially so subsequent passes can discover shared sub-expressions.
Circuit merge_circuits(const Circuit& first, const Circuit& second)
{
    Circuit combined = first;
    const int gate_offset = static_cast<int>(first.gates.size());
    for (TruthTable tt : second.targets) {
        combined.targets.push_back(tt);
    }
    for (Gate gate : second.gates) {
        for (int k = 0; k < 3; ++k) {
            if (gate.inputs[k] >= kNumPrimaryInputs) {
                gate.inputs[k] += gate_offset;
            }
        }
        combined.gates.push_back(gate);
    }
    for (int out : second.outputs) {
        combined.outputs.push_back(out >= kNumPrimaryInputs ? out + gate_offset : out);
    }
    return combined;
}

// Redirect every consumer (gate fanins and primary outputs) of `old_node` to
// read `new_node` instead. Callers follow with reorder_topological() and prune.
void replace_node(Circuit& circuit, int old_node, int new_node)
{
    for (Gate& gate : circuit.gates) {
        for (int k = 0; k < 3; ++k) {
            if (gate.inputs[k] == old_node) {
                gate.inputs[k] = new_node;
            }
        }
    }
    for (int& out : circuit.outputs) {
        if (out == old_node) {
            out = new_node;
        }
    }
}

// Compute the Maximum Fanout-Free Cone (MFFC) rooted at `root_node`.
//
// A gate belongs to MFFC(root_node) iff every path from that gate to any
// primary output passes through `root_node` (so replacing `root_node` without
// referencing any gate in MFFC(root_node) immediately makes the entire MFFC
// unreachable and eligible for pruning).
std::vector<bool> compute_mffc(const Circuit& circuit, int root_node,
                               int& mffc_gate_count)
{
    const int num_gates = static_cast<int>(circuit.gates.size());
    const std::size_t total_nodes = kNumPrimaryInputs + circuit.gates.size();

    // Primary outputs (other than root_node) can never enter the MFFC because
    // they are observed directly outside `root_node`.
    std::vector<bool> is_primary_output(total_nodes, false);
    for (int out : circuit.outputs) {
        is_primary_output[static_cast<std::size_t>(out)] = true;
    }

    // Build reverse adjacency lists (node -> gates that consume it).
    std::vector<std::vector<int>> fanouts(total_nodes);
    for (int g = 0; g < num_gates; ++g) {
        for (int k = 0; k < 3; ++k) {
            fanouts[static_cast<std::size_t>(circuit.gates[static_cast<std::size_t>(g)].inputs[k])]
                .push_back(kNumPrimaryInputs + g);
        }
    }

    // Fixed-point backward sweep: absorb any gate whose consumers are all
    // already inside `in_mffc`.
    std::vector<bool> in_mffc(total_nodes, false);
    in_mffc[static_cast<std::size_t>(root_node)] = true;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int g = num_gates - 1; g >= 0; --g) {
            const int node_id = kNumPrimaryInputs + g;
            if (in_mffc[static_cast<std::size_t>(node_id)] ||
                is_primary_output[static_cast<std::size_t>(node_id)] ||
                fanouts[static_cast<std::size_t>(node_id)].empty()) {
                continue;
            }
            bool all_consumers_inside = true;
            for (int consumer : fanouts[static_cast<std::size_t>(node_id)]) {
                if (!in_mffc[static_cast<std::size_t>(consumer)]) {
                    all_consumers_inside = false;
                    break;
                }
            }
            if (all_consumers_inside) {
                in_mffc[static_cast<std::size_t>(node_id)] = true;
                changed = true;
            }
        }
    }

    mffc_gate_count = 0;
    for (int g = 0; g < num_gates; ++g) {
        if (in_mffc[static_cast<std::size_t>(kNumPrimaryInputs + g)]) {
            ++mffc_gate_count;
        }
    }
    return in_mffc;
}

// ============================================================================
// Greedy shrinking passes and exact 2-gate completion oracle
// ============================================================================

// Pass 1 (1-for-0 elimination): delete any gate whose behaviour on its care
// mask already matches an existing non-TFO wire, or whose care mask is 0
// (completely unobservable at all primary outputs).
bool try_zero_gate_resub(Circuit& circuit)
{
    const std::vector<TruthTable> values = circuit.evaluate_all();
    const int total_nodes = static_cast<int>(values.size());
    for (int g = 0; g < static_cast<int>(circuit.gates.size()); ++g) {
        const int node_id = kNumPrimaryInputs + g;
        const TruthTable care = circuit.compute_care_mask(node_id, values);
        if (care == 0) {
            replace_node(circuit, node_id, 0);
            circuit.prune_dead_gates();
            return true;
        }
        const std::vector<bool> in_tfo = circuit.transitive_fanout(node_id);
        for (int candidate = 0; candidate < total_nodes; ++candidate) {
            if (in_tfo[static_cast<std::size_t>(candidate)]) {
                continue;
            }
            if (((values[static_cast<std::size_t>(candidate)] ^
                  values[static_cast<std::size_t>(node_id)]) & care) == 0) {
                replace_node(circuit, node_id, candidate);
                if (circuit.reorder_topological()) {
                    circuit.prune_dead_gates();
                    return true;
                }
            }
        }
    }
    return false;
}

// Pass 2 (2-for-1 absorption): when gate W consumes a fanout-1 gate U, try
// rebuilding W as a single LOP3 over non-TFO wires excluding U. If a match is
// found, U loses its sole consumer and prune_dead_gates() removes it.
bool try_absorb_fanout_one_input(Circuit& circuit, std::mt19937_64& rng)
{
    const std::vector<TruthTable> values = circuit.evaluate_all();
    const int total_nodes = static_cast<int>(values.size());
    const int num_gates = static_cast<int>(circuit.gates.size());

    // Count both gate fanins and primary-output references so a primary output
    // is never mistaken for a single-consumer internal gate.
    std::vector<int> fanout_count(static_cast<std::size_t>(total_nodes), 0);
    for (const Gate& gate : circuit.gates) {
        for (int k = 0; k < 3; ++k) {
            fanout_count[static_cast<std::size_t>(gate.inputs[k])]++;
        }
    }
    for (int out : circuit.outputs) {
        fanout_count[static_cast<std::size_t>(out)]++;
    }

    // Visit gates in random order so parallel threads explore different trees.
    std::vector<int> order(static_cast<std::size_t>(num_gates));
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);

    for (int g : order) {
        const int target_node = kNumPrimaryInputs + g;
        for (int k = 0; k < 3; ++k) {
            const int fanin_node = circuit.gates[static_cast<std::size_t>(g)].inputs[k];
            if (fanin_node < kNumPrimaryInputs ||
                fanout_count[static_cast<std::size_t>(fanin_node)] != 1) {
                continue;
            }
            const TruthTable care = circuit.compute_care_mask(target_node, values);
            const std::vector<bool> in_tfo = circuit.transitive_fanout(target_node);
            std::vector<int> available;
            for (int c = 0; c < total_nodes; ++c) {
                if (!in_tfo[static_cast<std::size_t>(c)] && c != fanin_node) {
                    available.push_back(c);
                }
            }
            const int m = static_cast<int>(available.size());
            for (int i = 0; i < m; ++i) {
                const TruthTable va = values[static_cast<std::size_t>(available[static_cast<std::size_t>(i)])];
                for (int j = i + 1; j < m; ++j) {
                    const TruthTable vb = values[static_cast<std::size_t>(available[static_cast<std::size_t>(j)])];
                    for (int l = j + 1; l < m; ++l) {
                        LutImm8 imm = 0;
                        if (fits_in_one_lop3(
                                va, vb,
                                values[static_cast<std::size_t>(available[static_cast<std::size_t>(l)])],
                                values[static_cast<std::size_t>(target_node)],
                                care, imm)) {
                            circuit.gates[static_cast<std::size_t>(g)] = {
                                {available[static_cast<std::size_t>(i)],
                                 available[static_cast<std::size_t>(j)],
                                 available[static_cast<std::size_t>(l)]},
                                imm};
                            circuit.reorder_topological();
                            circuit.prune_dead_gates();
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

// Exact 2-gate completion oracle:
// Search for helper gate g1 = LOP3(u, v, w, imm1) and output gate
// g2 = LOP3(a, b, g1, imm2) over `available` wires matching (target, care).
//
// How it avoids enumerating 2^64 possible helper truth tables:
//   For any fixed pair (a, b), the four classes (~a&~b, ~a&b, a&~b, a&b) divide
//   the 64 inputs. On any class where (target, care) is constant, g1 is a
//   don't-care. On any class where (target, care) has both 0s and 1s, g1 must
//   equal either `target` or `~target` on that class. Fixing split 0's polarity
//   by symmetry leaves at most 2^3 = 8 candidate (helper_value, helper_care)
//   specs, each tested directly with fits_in_one_lop3().
bool find_two_gate_replacement(const std::vector<TruthTable>& values,
                               const std::vector<int>& available,
                               TruthTable target_value, TruthTable care_mask,
                               Gate& helper_gate_out, Gate& root_gate_out,
                               std::mt19937_64& rng)
{
    const int m = static_cast<int>(available.size());
    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(static_cast<std::size_t>(m * (m - 1) / 2));
    for (int i = 0; i < m; ++i) {
        for (int j = i + 1; j < m; ++j) {
            pairs.push_back({available[static_cast<std::size_t>(i)],
                             available[static_cast<std::size_t>(j)]});
        }
    }
    // Randomising pair and triple order gives neutral 2-for-2 moves diversity.
    std::shuffle(pairs.begin(), pairs.end(), rng);

    std::vector<int> candidate_wires = available;
    std::shuffle(candidate_wires.begin(), candidate_wires.end(), rng);

    const TruthTable must_be_one = target_value & care_mask;
    const TruthTable must_be_zero = (~target_value) & care_mask;

    for (const auto& [node_a, node_b] : pairs) {
        const TruthTable a = values[static_cast<std::size_t>(node_a)];
        const TruthTable b = values[static_cast<std::size_t>(node_b)];
        const TruthTable classes[4] = {~a & ~b, ~a & b, a & ~b, a & b};

        // Classify each of the 4 (a, b) buckets as constant-0, constant-1, or split.
        TruthTable split_classes[4];
        int split_ids[4];
        int num_splits = 0;
        LutImm8 constant_imm = 0;
        for (int c = 0; c < 4; ++c) {
            const bool has_one = (must_be_one & classes[c]) != 0;
            const bool has_zero = (must_be_zero & classes[c]) != 0;
            if (has_one && has_zero) {
                split_classes[num_splits] = classes[c];
                split_ids[num_splits] = c;
                ++num_splits;
            } else if (has_one) {
                // Constant 1 on class c regardless of g1: set both bit 2c and 2c+1.
                constant_imm = static_cast<LutImm8>(
                    constant_imm | (1U << (2 * c)) | (1U << (2 * c + 1)));
            }
        }
        if (num_splits == 0) {
            continue; // Already representable in 0 or 1 gate over (a, b).
        }

        // Helper gate g1 is only cared about inside split classes.
        TruthTable helper_care = 0;
        for (int s = 0; s < num_splits; ++s) {
            helper_care |= split_classes[s] & care_mask;
        }

        // Symmetry: inverting g1 globally only swaps adjacent bits inside root_imm,
        // so split 0 can be pinned un-inverted, leaving 2^(num_splits - 1) <= 8 cases.
        const int num_polarities = 1 << (num_splits - 1);
        for (int polarity = 0; polarity < num_polarities; ++polarity) {
            TruthTable helper_value = 0;
            LutImm8 root_imm = constant_imm;
            for (int s = 0; s < num_splits; ++s) {
                const int c = split_ids[s];
                const bool invert = (s > 0) && (((polarity >> (s - 1)) & 1) != 0);
                if (!invert) {
                    helper_value |= target_value & split_classes[s];
                    root_imm = static_cast<LutImm8>(root_imm | (1U << (2 * c + 1)));
                } else {
                    helper_value |= (~target_value) & split_classes[s];
                    root_imm = static_cast<LutImm8>(root_imm | (1U << (2 * c)));
                }
            }

            // Ask the 1-gate oracle whether any triple (u, v, w) implements g1.
            for (int i = 0; i < m; ++i) {
                const TruthTable vu = values[static_cast<std::size_t>(candidate_wires[static_cast<std::size_t>(i)])];
                for (int j = i + 1; j < m; ++j) {
                    const TruthTable vv = values[static_cast<std::size_t>(candidate_wires[static_cast<std::size_t>(j)])];
                    for (int l = j + 1; l < m; ++l) {
                        LutImm8 helper_imm = 0;
                        if (fits_in_one_lop3(
                                vu, vv,
                                values[static_cast<std::size_t>(candidate_wires[static_cast<std::size_t>(l)])],
                                helper_value, helper_care, helper_imm)) {
                            helper_gate_out = {
                                {candidate_wires[static_cast<std::size_t>(i)],
                                 candidate_wires[static_cast<std::size_t>(j)],
                                 candidate_wires[static_cast<std::size_t>(l)]},
                                helper_imm};
                            // Caller fills inputs[2] with helper_gate's new node id.
                            root_gate_out = {{node_a, node_b, -1}, root_imm};
                            return true;
                        }
                    }
                }
            }
        }
    }
    return false;
}

// Pass 3 (3-for-2 MFFC resynthesis): for every gate whose exclusive cone
// contains at least 3 gates, strip the cone and try rebuilding its root in
// 2 gates from the remaining non-TFO wires.
bool try_mffc_three_for_two(Circuit& circuit, std::mt19937_64& rng)
{
    const std::vector<TruthTable> values = circuit.evaluate_all();
    const int total_nodes = static_cast<int>(values.size());
    const int num_gates = static_cast<int>(circuit.gates.size());

    std::vector<int> roots(static_cast<std::size_t>(num_gates));
    std::iota(roots.begin(), roots.end(), 0);
    std::shuffle(roots.begin(), roots.end(), rng);

    for (int root_gate : roots) {
        const int root_node = kNumPrimaryInputs + root_gate;
        int mffc_size = 0;
        const std::vector<bool> in_mffc = compute_mffc(circuit, root_node, mffc_size);
        if (mffc_size < 3) {
            continue; // Replacing <3 gates with 2 gates would not shrink.
        }
        const TruthTable care = circuit.compute_care_mask(root_node, values);
        const std::vector<bool> in_tfo = circuit.transitive_fanout(root_node);
        std::vector<int> available;
        for (int c = 0; c < total_nodes; ++c) {
            if (!in_tfo[static_cast<std::size_t>(c)] &&
                !in_mffc[static_cast<std::size_t>(c)]) {
                available.push_back(c);
            }
        }
        Gate helper_gate;
        Gate replacement_root;
        if (find_two_gate_replacement(values, available,
                                      values[static_cast<std::size_t>(root_node)],
                                      care, helper_gate, replacement_root, rng)) {
            // Append the new helper gate, point root_gate's third input at it,
            // then sort and prune: all remaining gates inside MFFC(root_node)
            // are now unreachable and drop away immediately.
            const int helper_id = kNumPrimaryInputs + static_cast<int>(circuit.gates.size());
            circuit.gates.push_back(helper_gate);
            replacement_root.inputs[2] = helper_id;
            circuit.gates[static_cast<std::size_t>(root_gate)] = replacement_root;
            circuit.reorder_topological();
            circuit.prune_dead_gates();
            return true;
        }
    }
    return false;
}

// Repeatedly apply all three strictly-shrinking passes until a fixed point is
// reached. Cheaper passes run first so expensive 2-gate searches run on smaller
// circuits.
void greedy_simplify(Circuit& circuit, std::mt19937_64& rng)
{
    bool improved = true;
    while (improved) {
        improved = false;
        while (try_zero_gate_resub(circuit)) {
            improved = true;
        }
        if (try_absorb_fanout_one_input(circuit, rng)) {
            improved = true;
            continue;
        }
        if (try_mffc_three_for_two(circuit, rng)) {
            improved = true;
            continue;
        }
    }
}

// ============================================================================
// Local-minimum escape moves and multi-threaded search drivers
// ============================================================================

// Apply one equivalence-preserving structural change to escape a local minimum:
//   - move 0: 1-for-1 random gate rewrite over non-TFO wires;
//   - move 1: 2-for-2 MFFC restructuring (preserves gate count);
//   - move 2: 1-for-2 expansion (only when `allow_grow` is true);
//   - move 3: duplicate one multi-fanout gate for a single consumer so a
//             subsequent 3-for-2 pass sees a larger MFFC.
bool random_escape_move(Circuit& circuit, std::mt19937_64& rng, bool allow_grow)
{
    const std::vector<TruthTable> values = circuit.evaluate_all();
    const int total_nodes = static_cast<int>(values.size());
    const int num_gates = static_cast<int>(circuit.gates.size());
    if (num_gates == 0) {
        return false;
    }

    const int move_kind = static_cast<int>(rng() % (allow_grow ? 4U : 3U));
    if (move_kind == 0) {
        // Move 0: replace one randomly chosen gate with a different LOP3 over
        // random non-TFO inputs that preserves its exact behaviour on `care`.
        const int g = static_cast<int>(rng() % static_cast<std::uint64_t>(num_gates));
        const int node_id = kNumPrimaryInputs + g;
        const TruthTable care = circuit.compute_care_mask(node_id, values);
        const std::vector<bool> in_tfo = circuit.transitive_fanout(node_id);
        std::vector<int> available;
        for (int c = 0; c < total_nodes; ++c) {
            if (!in_tfo[static_cast<std::size_t>(c)]) {
                available.push_back(c);
            }
        }
        const int m = static_cast<int>(available.size());
        if (m < 3) {
            return false;
        }
        for (int attempt = 0; attempt < 250; ++attempt) {
            const int i = static_cast<int>(rng() % static_cast<std::uint64_t>(m));
            const int j = static_cast<int>(rng() % static_cast<std::uint64_t>(m));
            const int l = static_cast<int>(rng() % static_cast<std::uint64_t>(m));
            if (i == j || j == l || i == l) {
                continue;
            }
            LutImm8 imm = 0;
            if (fits_in_one_lop3(
                    values[static_cast<std::size_t>(available[static_cast<std::size_t>(i)])],
                    values[static_cast<std::size_t>(available[static_cast<std::size_t>(j)])],
                    values[static_cast<std::size_t>(available[static_cast<std::size_t>(l)])],
                    values[static_cast<std::size_t>(node_id)], care, imm)) {
                const Gate replacement{
                    {available[static_cast<std::size_t>(i)],
                     available[static_cast<std::size_t>(j)],
                     available[static_cast<std::size_t>(l)]},
                    imm};
                const Gate& current = circuit.gates[static_cast<std::size_t>(g)];
                if (replacement.inputs[0] == current.inputs[0] &&
                    replacement.inputs[1] == current.inputs[1] &&
                    replacement.inputs[2] == current.inputs[2] &&
                    replacement.imm == current.imm) {
                    continue; // Skip no-op rewrites.
                }
                circuit.gates[static_cast<std::size_t>(g)] = replacement;
                circuit.reorder_topological();
                circuit.prune_dead_gates();
                return true;
            }
        }
        return false;
    }

    if (move_kind == 1 || move_kind == 2) {
        // Moves 1 & 2: re-synthesise a 2-gate (or 1-gate when expanding) MFFC
        // into a fresh 2-gate decomposition using different intermediate wires.
        std::vector<int> roots(static_cast<std::size_t>(num_gates));
        std::iota(roots.begin(), roots.end(), 0);
        std::shuffle(roots.begin(), roots.end(), rng);
        for (int g : roots) {
            const int node_id = kNumPrimaryInputs + g;
            int mffc_size = 0;
            const std::vector<bool> in_mffc = compute_mffc(circuit, node_id, mffc_size);
            if (move_kind == 1 && mffc_size != 2) continue;
            if (move_kind == 2 && (mffc_size > 2 || (mffc_size == 1 && !allow_grow))) continue;

            const TruthTable care = circuit.compute_care_mask(node_id, values);
            const std::vector<bool> in_tfo = circuit.transitive_fanout(node_id);
            std::vector<int> available;
            for (int c = 0; c < total_nodes; ++c) {
                if (!in_tfo[static_cast<std::size_t>(c)] &&
                    !in_mffc[static_cast<std::size_t>(c)]) {
                    available.push_back(c);
                }
            }
            Gate helper_gate;
            Gate replacement_root;
            if (find_two_gate_replacement(values, available,
                                          values[static_cast<std::size_t>(node_id)],
                                          care, helper_gate, replacement_root, rng)) {
                const int helper_id = kNumPrimaryInputs + static_cast<int>(circuit.gates.size());
                circuit.gates.push_back(helper_gate);
                replacement_root.inputs[2] = helper_id;
                circuit.gates[static_cast<std::size_t>(g)] = replacement_root;
                circuit.reorder_topological();
                circuit.prune_dead_gates();
                return true;
            }
        }
        return false;
    }

    // Move 3: clone one multi-fanout gate for a single consumer so the consumer
    // gains a private copy that subsequent 2-for-1 or 3-for-2 passes can absorb.
    std::vector<std::vector<std::pair<int, int>>> uses(static_cast<std::size_t>(total_nodes));
    for (int g = 0; g < num_gates; ++g) {
        for (int k = 0; k < 3; ++k) {
            uses[static_cast<std::size_t>(circuit.gates[static_cast<std::size_t>(g)].inputs[k])]
                .push_back({g, k});
        }
    }
    std::vector<int> multi_fanout;
    for (int g = 0; g < num_gates; ++g) {
        if (uses[static_cast<std::size_t>(kNumPrimaryInputs + g)].size() >= 2U) {
            multi_fanout.push_back(g);
        }
    }
    if (multi_fanout.empty()) {
        return false;
    }
    const int chosen_gate =
        multi_fanout[rng() % static_cast<std::uint64_t>(multi_fanout.size())];
    const auto& consumers = uses[static_cast<std::size_t>(kNumPrimaryInputs + chosen_gate)];
    const auto [consumer_gate, consumer_pin] =
        consumers[rng() % static_cast<std::uint64_t>(consumers.size())];
    const int clone_id = kNumPrimaryInputs + static_cast<int>(circuit.gates.size());
    circuit.gates.push_back(circuit.gates[static_cast<std::size_t>(chosen_gate)]);
    circuit.gates[static_cast<std::size_t>(consumer_gate)].inputs[consumer_pin] = clone_id;
    circuit.reorder_topological();
    return true;
}

// Emit the minimised circuit in the exact syntax expected by
// src/gpu/bitslice_composite_sbox_networks.inc, together with a live check.
void print_circuit(const std::string& label, const Circuit& circuit)
{
    std::printf("// %s: %zu LOP3 gates (verified=%d)\n",
                label.c_str(), circuit.gates.size(),
                static_cast<int>(circuit.matches_targets()));
    auto format_node = [](int node_id) -> std::string {
        if (node_id < kNumPrimaryInputs) {
            return "input" + std::to_string(node_id);
        }
        return "node" + std::to_string(node_id - kNumPrimaryInputs);
    };
    for (std::size_t g = 0; g < circuit.gates.size(); ++g) {
        const Gate& gate = circuit.gates[g];
        std::printf("    Word node%zu = ternary<0x%02X>(%s, %s, %s);\n",
                    g, static_cast<unsigned>(gate.imm),
                    format_node(gate.inputs[0]).c_str(),
                    format_node(gate.inputs[1]).c_str(),
                    format_node(gate.inputs[2]).c_str());
    }
    for (std::size_t o = 0; o < circuit.outputs.size(); ++o) {
        std::printf("    // output[%zu] = %s\n",
                    o, format_node(circuit.outputs[o]).c_str());
    }
    std::fflush(stdout);
}

// Multi-threaded search for one 6-input single-output S-box.
// Each thread repeatedly builds a fresh random Shannon tree, simplifies it
// greedily, then runs 300 escape-and-simplify iterations bounded within +2
// gates of its local best before restarting from a new variable ordering.
Circuit optimise_single_sbox(const std::string& label, TruthTable target,
                             int seconds, int num_threads)
{
    std::mutex best_mutex;
    Circuit global_best;
    std::size_t global_best_size = 999U;

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            // Mix thread id and target table so every thread explores a unique stream.
            std::mt19937_64 rng(0xD1B54A32D192ED03ULL ^
                                (static_cast<std::uint64_t>(t + 1) * 0x94D049BB133111EBULL) ^
                                target);
            while (std::chrono::steady_clock::now() < deadline) {
                Circuit current = build_random_shannon_seed(target, rng);
                greedy_simplify(current, rng);
                Circuit local_best = current;
                for (int step = 0; step < 300; ++step) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        break;
                    }
                    // Allow occasional +1 gate growth only near the local best.
                    const bool allow_grow =
                        (current.gates.size() <= local_best.gates.size() + 1U) &&
                        ((rng() % 5U) == 0U);
                    random_escape_move(current, rng, allow_grow);
                    greedy_simplify(current, rng);
                    if (current.gates.size() > local_best.gates.size() + 2U) {
                        current = local_best; // Revert unproductive detours.
                    } else if (current.gates.size() < local_best.gates.size() &&
                               current.matches_targets()) {
                        local_best = current;
                    }
                }
                if (local_best.matches_targets()) {
                    std::lock_guard<std::mutex> lock(best_mutex);
                    if (local_best.gates.size() < global_best_size) {
                        global_best_size = local_best.gates.size();
                        global_best = local_best;
                    }
                }
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    print_circuit(label, global_best);
    return global_best;
}

// Multi-threaded joint 2-output search for S-box 5 (output + feedback).
// One in three restarts refines the current global best to deepen cross-cone
// sharing; the other two start from fresh random Shannon pairs to avoid
// converging prematurely onto one shared topology.
Circuit optimise_joint_sbox5(const Circuit& seed_output,
                             const Circuit& seed_feedback,
                             int seconds, int num_threads)
{
    std::mutex best_mutex;
    Circuit global_best = merge_circuits(seed_output, seed_feedback);
    std::size_t global_best_size = global_best.gates.size();

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(num_threads));
    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            std::mt19937_64 rng(0x517CC1B727220A95ULL ^
                                (static_cast<std::uint64_t>(t + 1) * 0xBF58476D1CE4E5B9ULL));
            int restart = 0;
            while (std::chrono::steady_clock::now() < deadline) {
                Circuit current;
                if ((restart % 3) == 0) {
                    std::lock_guard<std::mutex> lock(best_mutex);
                    current = global_best;
                } else {
                    Circuit out_cone = build_random_shannon_seed(kSbox5Output, rng);
                    Circuit fb_cone = build_random_shannon_seed(kSbox5Feedback, rng);
                    greedy_simplify(out_cone, rng);
                    greedy_simplify(fb_cone, rng);
                    current = merge_circuits(out_cone, fb_cone);
                }
                ++restart;
                greedy_simplify(current, rng);
                Circuit local_best = current;
                for (int step = 0; step < 300; ++step) {
                    if (std::chrono::steady_clock::now() >= deadline) {
                        break;
                    }
                    const bool allow_grow =
                        (current.gates.size() <= local_best.gates.size() + 1U) &&
                        ((rng() % 5U) == 0U);
                    random_escape_move(current, rng, allow_grow);
                    greedy_simplify(current, rng);
                    if (current.gates.size() > local_best.gates.size() + 2U) {
                        current = local_best;
                    } else if (current.gates.size() < local_best.gates.size() &&
                               current.matches_targets()) {
                        local_best = current;
                    }
                }
                if (local_best.matches_targets()) {
                    std::lock_guard<std::mutex> lock(best_mutex);
                    if (local_best.gates.size() < global_best_size) {
                        global_best_size = local_best.gates.size();
                        global_best = local_best;
                    }
                }
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    print_circuit("S5_joint", global_best);
    return global_best;
}

}  // namespace

int main()
{
    const int threads =
        std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    std::printf("Running CMD05 LOP3 resynthesiser on %d threads...\n", threads);

    // Minimise S1–S4 independently (each feeds its own output bit in q[0..3]).
    // Time budgets (in seconds) match the run that produced the 8/9/9/9/16
    // networks in src/gpu/bitslice_composite_sbox_networks.inc.
    optimise_single_sbox("S1", kSbox1, 8, threads);
    optimise_single_sbox("S2", kSbox2, 8, threads);
    optimise_single_sbox("S3", kSbox3, 8, threads);
    optimise_single_sbox("S4", kSbox4, 10, threads);

    // Minimise S5's two cones individually first to build a strong starting
    // point, then co-optimise them into one shared 2-output network whose care
    // masks cover both output[0] (S5 output) and output[1] (S5 feedback).
    const Circuit s5_out = optimise_single_sbox("S5_output", kSbox5Output, 8, threads);
    const Circuit s5_fb = optimise_single_sbox("S5_feedback", kSbox5Feedback, 8, threads);
    optimise_joint_sbox5(s5_out, s5_fb, 20, threads);
    return 0;
}
```
