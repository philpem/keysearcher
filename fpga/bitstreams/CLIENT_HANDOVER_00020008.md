# Client image handover: build 0x00020008

Program `cmd05_fibre_ctrl360_quad_protocol_v2_telemetry_00020008.bit` for
client and distributed-workpool development.

- SHA-256: `a92977f5a03fa781cadf2ff029274ae475f25993ac732df965adfc41b00bcb2d`
- Geometry: five tiles, 72 lanes per tile, 360 lanes total
- Clocks: 100 MHz control/lane clock, 150 MHz nonlinear-function clock and
  50 MHz System Monitor clock
- Expected throughput: approximately 6.18 million candidates/s, unchanged
  from the equivalent 5 x 72 datapath in builds `0x00020006` and `0x00020007`
- Protocol: version 2, build `0x00020008`, feature mask `0x0000003F`
- Search request length: 78 bytes (`18 + 12 * 5`)
- Search response length: 22 bytes

## Correctness fix and affected images

Build `0x00020008` fixes GitHub issue #1.  The fibre engine previously cleared
only the destination side of the round-23 completion-toggle synchronizer at
the start of every command.  If the persistent source toggle was high, its
resynchronization looked like a new completion and the engine consumed the
previous fibre's round-23 byte.  This caused deterministic false negatives
after particular command histories.

Source history places the faulty per-command reset in commit `984c226`.  Every
numbered protocol-v2 image from `0x00020001` through `0x00020007` contains it.
The retained builds `0x00020002`, `0x00020005`, `0x00020006` and `0x00020007`
must therefore not be used for multi-command search service.  Builds
`0x00020003` and `0x00020004` were experimental/unretained but are affected as
well.  Earlier one-shot board tests did not expose the persistent-state fault.

The protocol format and feature bits are unchanged.  Clients may treat build
`0x00020008` as the corrected successor to `0x00020007`; no duplicate-search
workaround is required or recommended.

## Qualification

The integrated regression reproduced the old failure before the fix: after a
different fibre primed the completion toggle, the next group-0 known-positive
search returned bitmap zero with status zero.  The corrected RTL passes that
sequence plus:

- consecutive positive searches with information and telemetry requests
  interleaved;
- positive, one-bit-different negative and restored runtime targets;
- minimum and maximum canonical fibres (all-zero and all-`FF` keys);
- partial active masks and simultaneous matches in both simulated tiles; and
- the complete repository simulation suite.

Automatic place-and-route used no manual floorplanning.  The routed image uses
168,572 physical LUTs, 129,942 registers and 50,727 occupied slices.  Static
timing passed with +0.129 ns at 100 MHz, +0.351 ns at 150 MHz and +15.062 ns at
50 MHz; timing score and unrouted-net count were both zero.

The exact retained bitstream was programmed on the board and reported the
identity above.  Non-retrying hardware qualification passed:

- minimum, low, high, maximum and established `23..29` positive vectors;
- a 16,581,375-candidate central fibre, matching at ordinal 8,290,687;
- immediate negative/restored targets and partial active masks;
- simultaneous matches on all five tiles (`active=match=0x1F`);
- 100 alternating minimum/maximum positive commands with telemetry and
  capability queries interleaved; and
- a further 1,000 alternating minimum/maximum positive commands, all 1,000
  returning the expected match without retry.

Run the same qualification on another board with:

```bash
python3 host/qualify_fibre.py --expected-build 0x00020008
```

System Monitor telemetry remains advisory.  This board reports impossible raw
temperature and supply values, consistent with iMPACT; clients must not use
those readings for automatic protection without board-specific validation.
