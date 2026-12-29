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
| `cmd05_fibre_ctrl1344_wavefront_250_clkgate_conservative_00020019.bit` | v3, 6 x 224 clock-gated lanes | 16.28 million candidates/s at the five-tile PCIe power limit; 19.53 million candidates/s with external power | +0.095 ns at 100 MHz, +0.004 ns at 250 MHz | Board-qualified unified image | `a0e22f905392349a1a8c907a8e07cbfa74b586089a2b15ffde1c11f39b9f63fa` |

Build `0x00020019` was integrated from `keysearcher-fpga` commit `dc21ef4`.
Its six independent `BUFGCE`-gated tiles let the protocol-v3 active mask set
the runtime power level without changing frame geometry. The exact image
passed the complete non-retrying hardware suite and sustained five active
tiles on the HP t610 Plus PCIe slot at 16,278,000 candidates/s. Six-tile mode
requires the board's external 12 V supply. See
[`CLIENT_HANDOVER_00020019.md`](CLIENT_HANDOVER_00020019.md) for framing,
clock-gating behavior, implementation evidence and qualification details.

At connection time, the client reports the discovered image identity,
capabilities, geometry, configured tile limit and clocks. For example:

```text
[fpga-a] FPGA image: protocol v3, build 0x00020019, features 0x0000007F; geometry 6 tiles, 1344 lanes; active-tile limit 5; clocks 100000000/250000000 Hz.
[fpga-a]   feature bit 0 (0x00000001): runtime target
[fpga-a]   feature bit 1 (0x00000002): CRC-16 protection
[fpga-a]   feature bit 2 (0x00000004): active-tile mask
[fpga-a]   feature bit 3 (0x00000008): tile match bitmap
[fpga-a]   feature bit 4 (0x00000010): sequence numbers
[fpga-a]   feature bit 5 (0x00000020): telemetry
[fpga-a]   feature bit 6 (0x00000040): matching-batch reporting
```

The information-response feature word has the following defined bits. Clients
accept additional bits so a newer image can expose optional capabilities, but
report them as unknown until their meaning is implemented and documented.

| Bit | Mask | Meaning |
|---:|---:|---|
| 0 | `0x00000001` | The search target is supplied at run time. |
| 1 | `0x00000002` | Command and response frames use CRC-16 protection. |
| 2 | `0x00000004` | Search commands select active tiles with a mask. |
| 3 | `0x00000008` | Search responses identify matching tiles with a bitmap. |
| 4 | `0x00000010` | Commands and responses carry sequence numbers. |
| 5 | `0x00000020` | The image provides the advisory telemetry endpoint. |
| 6 | `0x00000040` | Protocol-v3 matches identify the first matching lane batch. |
| 7..31 | — | Reserved; no meaning is currently defined. |

The build ID is an opaque 32-bit identity for the complete FPGA image. Existing
images conventionally use `0x0002xxxx` and have incremented the low 16 bits,
but no semantic meaning is defined for the high `0x0002` value. In particular,
it is not the protocol version: protocol-v2 and protocol-v3 images both use
that prefix. Clients must use the separately reported protocol version,
feature word and geometry for compatibility decisions, and compare the complete
build ID only when image identity matters.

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

The protocol version and complete build ID are part of the backend fingerprint
recorded by the control plane. FPGA logic changes must therefore use a new build
ID even when protocol framing does not change.
