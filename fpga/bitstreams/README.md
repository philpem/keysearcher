# FPGA images

The client supports versions 2 and 3 of the CMD05 UART protocol. It discovers
the running image's protocol, geometry and clocks; it does not require an
image-specific client build.

Protocol v3 reports the first matching 80-candidate batch for each tile. The
client treats this only as a hint and verifies that bounded interval on the CPU.
If the FPGA reports matches in more than one batch, the overflow flag makes the
client verify the complete fibre instead. Protocol-v2 matches continue to select
complete fibres.

| Current release image | Protocol and geometry | Expected throughput | Timing slack | Qualification | SHA-256 |
|---|---|---:|---:|---|---|
| `cmd05_fibre_ctrl400_quad_protocol_v3_match_batch_0002000B.bit` | v3, 5 x 80 lanes | 6.86 million candidates/s measured | +0.154 ns at 100 MHz, +0.391 ns at 150 MHz | Board-qualified production image | `e903a809f3418249584fb6da4c44195c79d05d0dbd7a0f0065619d3539125b5b` |

Build `0x0002000B` was built from `keysearcher-fpga` source/image commit
`6152807`; handover commit `6a64d95` records the retained image. Its retained
hardware run measured 6,863,174 candidates/s across five tiles. The
non-retrying suite covered boundary and runtime-target positives, immediate
target changes, partial masks, simultaneous matches, matching-batch CPU
confirmation, telemetry interleaving and an 82,906,875-candidate throughput
batch. See
[`CLIENT_HANDOVER_0002000B.md`](CLIENT_HANDOVER_0002000B.md) for framing,
matching-batch validation, implementation evidence and qualification details.

The source repository retains earlier images and handovers as historical
provenance and for protocol-compatibility development. Release packages contain
only the current production image above so deployment presents one unambiguous
programming choice.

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
