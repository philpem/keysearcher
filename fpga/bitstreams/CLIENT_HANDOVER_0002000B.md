# Client image handover: build 0x0002000B

Use `cmd05_fibre_ctrl400_quad_protocol_v3_match_batch_0002000B.bit` for
protocol-v3 matching-batch integration.

- Source/image revision: `6152807` (`Add protocol v3 matching-batch reporting`)
- SHA-256: `e903a809f3418249584fb6da4c44195c79d05d0dbd7a0f0065619d3539125b5b`
- Geometry: five tiles, 80 lanes per tile, 400 lanes total
- Clocks: 100 MHz control/lane, 150 MHz nonlinear-function and 50 MHz monitor
- Protocol: version 3, build `0x0002000B`, feature mask `0x0000007F`
- Search request length: 78 bytes (`18 + 12 * 5`)
- Search response length: 38 bytes (`23 + 3 * 5`)
- Board throughput: 6,863,174 candidates/s for a five-tile large negative
  batch (82,906,875 candidates in 1,207,996,050 control cycles)

## Version-3 search response

All multi-byte fields are little-endian:

```text
offset  size  field
0       4     A5 5A 03 01
4       4     echoed sequence
8       1     active-tile mask
9       1     tile match bitmap
10      1     tile overflow bitmap
11      15    five uint24 first-matching-batch bases, tile order
26      8     execution cycles
34      2     status flags
36      2     CRC-16/CCITT-FALSE, low byte first
```

Feature bit 6 (`0x00000040`) advertises matching-batch reporting. Protocol v2
clients must reject this image rather than parsing its longer search response.
The search request payload is otherwise unchanged apart from version byte 3.

For each active tile:

- no match means overflow and batch base are both zero;
- match without overflow means verify every canonical ordinal in
  `[base, min(base + 80, fibre_size))` against the command's runtime target;
- overflow means at least two distinct batches matched, so ignore the limited
  window as a completeness result and verify the complete fibre;
- several matching lanes in one batch do not set overflow; and
- emit every CPU-confirmed key, not only the first.

Reject an overflow bit without its match bit, data on an inactive tile, a base
that is not divisible by 80, or a base outside the canonical fibre. The FPGA
result is a search hint; independent CPU verification remains authoritative.

## Qualification state

Repository simulation passes engine scenarios for no match, first/later/final
partial batch matches, several matching lanes, distinct-batch overflow and
consecutive-command reset. Protocol simulations cover four-, five- and
seven-tile framing, CRC/error responses, incompatible v2 rejection and atomic
result capture. The standalone host tests cover malformed metadata, clipped
intervals, overflow fallback, multiple verifier records and six independent
runtime-target vectors.

Automatic placement and routing used no floorplanning. The retained route uses
184,695 LUTs, 142,867 registers and 53,488 occupied slices. Static timing
passed with +0.154 ns at 100 MHz, +0.391 ns at 150 MHz and timing score zero;
DRC reported no errors or warnings.

The retained image was programmed on the board and reported build
`0x0002000B`, five tiles, 400 lanes, 100/150 MHz clocks and feature mask
`0x0000007F`. The non-retrying hardware suite passed:

- minimum, low, high, maximum and established `23..29` positive vectors;
- a one-bit-different negative target followed immediately by the restored
  positive target;
- partial active masks and simultaneous matches on all five tiles;
- a 16,581,375-candidate central fibre with its reported batch independently
  confirmed by the scalar runtime-target verifier;
- 100 alternating minimum/maximum positive commands, with capability and
  telemetry requests interleaved; and
- the 82,906,875-candidate five-tile throughput batch above.

No search was retried. Build `0x00020008` remains the protocol-v2 fallback.
Run the same qualification on another board with:

```bash
python3 host/qualify_fibre.py --expected-build 0x0002000B
```

System Monitor values on this board remain physically impossible (roughly
205 C and 2.8 V supplies), consistent with iMPACT. Telemetry transport works,
but clients must not use these values for protection without board-specific
validation.
