# Client image handover: build 0x00020015

Use
`cmd05_fibre_ctrl304_cslow_shareda_p72_staged_onehot_280_vco1120_00020015.bit`
for the highest-throughput qualified Virtex-6 configuration.

- SHA-256: `69c6641de1731918e1e04030341bbfecb13872f27093624efb4a5143cbb26f5e`
- Geometry: four tiles, 76 consumer lanes per tile, 304 lanes total
- Shared-A producer: 72 records per tile and producer window
- Clocks: 100 MHz control/lane, 280 MHz nonlinear-function and 50.91 MHz monitor
- Protocol: version 3, build `0x00020015`, feature mask `0x0000007F`
- Search request length: 66 bytes (`18 + 12 * 4`)
- Search response length: 35 bytes (`23 + 3 * 4`)
- Board throughput: 7,492,761 candidates/s mean over five all-tile runs

The protocol and independent CPU-verification requirements are identical to
build `0x0002000B`; response geometry is derived from the information response
and must not be hard-coded for five tiles. A no-match result uses zero batch
base and zero overflow. A match without overflow identifies one 76-candidate
consumer batch for independent verification. Overflow requires verification
of the complete canonical fibre.

## Qualification state

The retained image was generated only after conservative static timing passed
with Production speed file 1.17 and timing score zero. Detailed TRACE covered
4,357,065 constrained paths. Setup slack is +0.094 ns at 100 MHz and +0.013 ns
at 280 MHz; hold slack is +0.006 ns and +0.010 ns. The exception audit accounts
for all 67,367 expanded PIN TIG constraints, the intended 86-path System
Monitor exception and no clock-domain overlap. Bitgen reported zero DRC errors
or warnings.

The image reported the expected build, geometry, clocks and feature mask on
the XC6VLX365T board. The non-retrying hardware suite passed:

- minimum, low, high, maximum and established `23..29` positive vectors;
- a one-bit-different negative target immediately followed by its positive;
- partial active masks and simultaneous matches in all four tiles;
- a 16,581,375-candidate central fibre with independent CPU confirmation;
- 100 alternating minimum/maximum commands with capability and telemetry
  requests interleaved; and
- five 66,325,500-candidate sustained-throughput searches.

The sustained runs measured 7,492,714--7,492,787 candidates/s, averaging
7,492,761. No search was retried. Run the same qualification on another board
with:

```bash
python3 host/qualify_fibre.py --expected-build 0x00020015
```

System Monitor transport works, but the current board reports impossible
values around 203 C and 2.8 V. Clients must not use those readings for
protection without board-specific validation.
