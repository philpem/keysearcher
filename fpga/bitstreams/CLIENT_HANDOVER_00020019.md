# Client image handover: build 0x00020019

Use
`cmd05_fibre_ctrl1344_wavefront_250_clkgate_conservative_00020019.bit`
as the unified runtime-power-selectable Virtex-6 performance configuration.

- SHA-256: `a0e22f905392349a1a8c907a8e07cbfa74b586089a2b15ffde1c11f39b9f63fa`
- Geometry: six tiles, 224 lanes per tile, 1,344 lanes total
- Architecture: BRAM-backed wavefront `core2_fast` (two NLF transitions per fast clock) with per-tile `BUFGCE` clock gating
- Clocks: 100 MHz control, 250 MHz nonlinear-function (`DIVCLK=1`, 1.00 GHz VCO) and 50 MHz monitor
- Protocol: version 3, build `0x00020019`, feature mask `0x0000007F`
- Search request length: 90 bytes (`18 + 12 * 6`)
- Search response length: 41 bytes (`23 + 3 * 6`)
- Board throughput (runtime selectable via `active_mask` / `--max-tiles`):
  - **Idle (0 tiles):** `0 W` dynamic power (all six `BUFGCE` buffers stopped)
  - **4 tiles (`--max-tiles 4`, PCIe conservative low-power):** `13.022 Mcand/s` (`509,320,321` slow cycles per 66.3M-candidate batch)
  - **5 tiles (`--max-tiles 5`, HP t610 Plus PCIe sustained):** `16.278 Mcand/s` (`2.17x` build `0x00020015`)
  - **6 tiles (`--max-tiles 6` / default, external 12 V DC high-power):** `19.534 Mcand/s` (`2.61x` build `0x00020015`, `2.85x` build `0x0002000B`)

Because each tile owns an independent glitch-free `BUFGCE` enabled solely when
its bit in `active_mask` is set (with 4-cycle start warmup and 4-cycle done
cooldown), the host selects low-power PCIe-slot operation or full high-power
external 12 V DC operation per search request with zero protocol changes.
Inactive tiles receive zero fast clock edges and draw zero dynamic power.

The protocol and independent CPU-verification requirements are identical to
builds `0x0002000B`, `0x00020015` and `0x00020018`; response geometry is derived
from the information response and must not be hard-coded. A match without
overflow identifies one 224-candidate consumer batch for independent verification.
Overflow requires verification of the complete canonical fibre.

## Qualification state

The retained image was generated only after conservative static timing passed
with Production speed file 1.17 and timing score zero. Detailed TRACE covered
1,614,169 constrained paths. Setup slack is +0.095 ns at 100 MHz and +0.004 ns
at 250 MHz; hold slack is +0.052 ns and +0.005 ns. Area is 44,592 occupied
slices (78%), 131,065 LUTs (57%), 137,459 registers (30%), 24 `RAMB36E1` blocks
and 10 `BUFG`/`BUFGCTRL` buffers (4 global + 6 per-tile `BUFGCE`). The exception
audit accounts for 782 expanded PIN TIG constraints (including 6
`tile_clk_en_slow` synchroniser inputs), the intended 86-path System Monitor
exception and no clock-domain overlap. Bitgen reported zero DRC errors or
warnings.

The exact bitstream passed the complete non-retrying `host/qualify_fibre.py`
suite directly on the HP t610 Plus host (`thinclient`, PCIe slot power),
followed immediately by back-to-back sustained power-mode soaks:

- minimum, low, high, maximum and established `23..29` positive vectors;
- a one-bit-different negative target immediately followed by its positive;
- partial active masks and simultaneous matches in all six tiles (`0x3F`);
- a 16,581,375-candidate central fibre with independent CPU confirmation;
- all geometry-adaptive extended sweeps (`exact-batch` 224 ordinals, `tail-one`
  225 ordinals, `multi-radix` 385 ordinals, `high-sum` 286 ordinals — 1,120
  key-ordinal targets total), single-tile routing across all six tiles `0..5`,
  non-contiguous (`0x21`) and heterogeneous masks, central batch-0 lane-223 and
  final-key (`ordinal=16,581,374`) extremes, and full-fibre negative→positive
  replay;
- 100 alternating minimum/maximum commands with capability and telemetry
  requests interleaved;
- 6-tile high-power burst verification (`19.534 Mcand/s`, `509,320,321` cycles);
- 3-minute continuous 4-tile low-power soak (`36` batches, `2.39 billion`
  candidates at `13.022 Mcand/s`, zero stalls); and
- 3-minute continuous 5-tile PCIe-slot soak (`36` batches, `2.98 billion`
  candidates at `16.278 Mcand/s`, zero stalls — `5.37 billion` candidates
  continuously on PCIe slot power).

Run the same qualification on another board with:

```bash
python3 host/qualify_fibre.py --expected-build 0x00020019
```

Use `--max-tiles 4` or `--max-tiles 5` in `host/fibre_control.py` when powering
the board solely from a low-power PCIe slot (such as an HP t610 Plus), and omit
`--max-tiles` (or pass `--max-tiles 6`) when powered via the external 12 V DC
jack.

System Monitor transport works, but the current board reports impossible
values around 205 C and 2.8 V due to its external analogue reference. Clients
must not use those readings for protection without board-specific validation.
