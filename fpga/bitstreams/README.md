# FPGA images

The client supports versions 2 and 3 of the CMD05 UART protocol. It discovers
the running image's protocol, geometry and clocks; it does not require an
image-specific client build.

Protocol v3 reports the first matching 80-candidate batch for each tile. The
client treats this only as a hint and verifies that bounded interval on the CPU.
If the FPGA reports matches in more than one batch, the overflow flag makes the
client verify the complete fibre instead. Protocol-v2 matches continue to select
complete fibres.

| Image | Protocol and geometry | Expected throughput | Timing slack | Qualification | SHA-256 |
|---|---|---:|---:|---|---|
| `cmd05_fibre_ctrl400_quad_protocol_v3_match_batch_0002000B.bit` | v3, 5 x 80 lanes | approximately 6.87 million candidates/s | +0.154 ns at 100 MHz, +0.391 ns at 150 MHz | Static timing and simulation passed; board qualification pending | `e903a809f3418249584fb6da4c44195c79d05d0dbd7a0f0065619d3539125b5b` |
| `cmd05_fibre_ctrl360_quad_protocol_v2_telemetry_00020008.bit` | v2, 5 x 72 lanes | approximately 6.18 million candidates/s | +0.129 ns at 100 MHz, +0.351 ns at 150 MHz | Board-qualified fallback | `a92977f5a03fa781cadf2ff029274ae475f25993ac732df965adfc41b00bcb2d` |

Build `0x0002000B` was built from `keysearcher-fpga` source/image commit
`6152807`; handover commit `6a64d95` records the retained image. Its
6.87-million-candidate/s figure is projected from a measured
5 x 72-lane image rather than measured on this build. See
[`CLIENT_HANDOVER_0002000B.md`](CLIENT_HANDOVER_0002000B.md) for framing,
matching-batch validation, implementation evidence and the required non-retrying
board qualification.

Build `0x00020008` reports feature mask `0x0000003f`, including advisory
System Monitor telemetry. It fixes a persistent completion-toggle state defect
which could produce false negatives after particular command histories. Every
numbered protocol-v2 image from `0x00020001` through `0x00020007` contains that
defect and must not be used for distributed search; the affected retained
images were removed from this repository.

Qualification included minimum and maximum canonical fibres, runtime target
changes, partial masks, simultaneous matches on all five tiles, a
16,581,375-candidate central fibre and 1,000 alternating minimum/maximum
positive commands without retry. See
[`CLIENT_HANDOVER_00020008.md`](CLIENT_HANDOVER_00020008.md) for the defect,
timing and hardware evidence.

The project's qualification board returns unreliable temperature and voltage
readings, possibly because its System Monitor VDDA supply is absent. This is a
property of that board, not the telemetry protocol or necessarily other users'
hardware. Telemetry must remain advisory and must not control search operation.

Verify the image before programming it:

```sh
sha256sum fpga/bitstreams/*.bit
```

The protocol version and build ID are part of the backend fingerprint recorded
by the control plane. FPGA logic changes must therefore use a new build ID even
when protocol framing does not change.
