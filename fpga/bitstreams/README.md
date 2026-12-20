# FPGA images

The client supports versions 2 and 3 of the CMD05 UART protocol. It discovers
the running image's protocol, geometry and clocks; it does not require an
image-specific client build.

Protocol v3 reports the first matching consumer-lane batch for each tile. The
batch width is the image's reported lane count divided by its tile count. The
client treats this only as a hint and verifies that bounded interval on the CPU.
If the FPGA reports matches in more than one batch, the overflow flag makes the
client verify the complete fibre instead. Protocol-v2 matches continue to
select complete fibres.

| Current release image | Protocol and geometry | Expected throughput | Timing slack | Qualification | SHA-256 |
|---|---|---:|---:|---|---|
| `cmd05_fibre_ctrl304_cslow_shareda_p72_staged_onehot_280_vco1120_00020015.bit` | v3, 4 x 76 consumer lanes | 7.49 million candidates/s measured | +0.094 ns at 100 MHz, +0.013 ns at 280 MHz | Board-qualified production image | `69c6641de1731918e1e04030341bbfecb13872f27093624efb4a5143cbb26f5e` |

Build `0x00020015` was built and qualified in `keysearcher-fpga` commit
`b479246`. Its retained five-run hardware mean was 7,492,761 candidates/s
across four tiles. The non-retrying suite covered boundary and runtime-target
positives, immediate target changes, partial masks, simultaneous matches,
matching-batch CPU confirmation, telemetry interleaving and five
66,325,500-candidate throughput runs. See
[`CLIENT_HANDOVER_00020015.md`](CLIENT_HANDOVER_00020015.md) for framing,
shared-A geometry, implementation evidence and qualification details.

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
