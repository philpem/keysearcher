# Qualified FPGA images

These Xilinx bitstreams implement version 2 of the CMD05 UART protocol used by
the `fpga` worker backend. The client discovers geometry and clock information
from the running image; the images do not require separate client builds.
The recommended image was built from `acm-cmd05-fpga` revision
`b752bb939b82b2d006dba1e42d01f5d99daa44b6`. The retained legacy images were
built from `tools/fpga_cmd05_verifier` at `bsb-acm-re` revision
`3e0a5f9cf85dc05919d5d4da9366d897d4af132d`.

| Image | Role | Geometry | Clocks | Measured throughput | Fast timing slack | SHA-256 |
|---|---|---|---|---:|---:|---|
| `cmd05_fibre_ctrl360_quad_protocol_v2_00020006.bit` | Recommended stable image | 5 tiles, 360 lanes | 100 MHz control, 150 MHz nonlinear-function clock | 6,186,900 candidates/s | +0.043 ns | `2079ce0a6bcbdd8a910b4a00d01cf1094e5d3114b8f07e08e8c12d73ce3724aa` |
| `cmd05_fibre_ctrl320_quad_protocol_v2_00020004.bit` | Previous maximum-throughput fallback | 5 tiles, 320 lanes | 100 MHz control, 160 MHz nonlinear-function clock | 5,857,301 candidates/s | +0.010 ns | `098cf261cce0219aa859d367e19770f80e985263ab306f584c13b288ca138f07` |
| `cmd05_fibre_ctrl448_protocol_v2_00020002.bit` | Higher-timing-margin fallback | 7 tiles, 448 lanes | 100 MHz control, 200 MHz nonlinear-function clock | 5,246,470 candidates/s | +0.403 ns | `3ba067413ce89d43de0c798ea30bc5ec6bf6ba916f15a20fb15823e7a6862dbe` |

All images report feature mask `0x0000001f` and accept a runtime target. Lane
count is image-specific: build `0x00020006` uses 72 lanes per tile; the fallback
images use 64. Build `0x00020006` passed positive and negative runtime-target
tests, simultaneous matches on all five tiles, and a 22,826,650-candidate soak.
Build `0x00020004` passed the same target and simultaneous-match tests plus a
51.5-million-candidate soak. Build `0x00020002` remains useful when its larger
fast-clock timing margin is preferable.

Verify an image before programming it:

```sh
sha256sum fpga/bitstreams/*.bit
```

The build ID is part of the backend fingerprint recorded by the control plane.
FPGA logic changes must therefore use a new build ID even when protocol framing
does not change.
