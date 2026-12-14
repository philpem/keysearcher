# Qualified FPGA image

This Xilinx bitstream implements version 2 of the CMD05 UART protocol used by
the `fpga` worker backend. The client discovers geometry and clock information
from the running image; it does not require an image-specific client build.

The corrected image was built from `keysearcher-fpga` revision
`7f99c836f51fe83fcee16b98cfa02077fec3f5a3`. The retained file at that
revision has the exact digest recorded below.

| Image | Geometry | Clocks | Expected throughput | Fast timing slack | SHA-256 |
|---|---|---|---:|---:|---|
| `cmd05_fibre_ctrl360_quad_protocol_v2_telemetry_00020008.bit` | 5 tiles, 360 lanes | 100 MHz control, 150 MHz nonlinear-function | approximately 6.18 million candidates/s | +0.351 ns | `a92977f5a03fa781cadf2ff029274ae475f25993ac732df965adfc41b00bcb2d` |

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

The build ID is part of the backend fingerprint recorded by the control plane.
FPGA logic changes must therefore use a new build ID even when protocol framing
does not change.
