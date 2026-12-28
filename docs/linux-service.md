# Linux system service

The release archive contains example systemd units for a continuously running
worker and, on Xilinx FPGA hosts, programming the board before work begins.
The examples deliberately keep site-specific values in root-owned environment
files. They do not require a shell in the worker's startup path.

## Install the worker

The examples use a dedicated unprivileged account and `/opt/keysearcher` for
the unpacked release:

```sh
sudo useradd --system --user-group --home-dir /var/lib/keysearcher \
  --shell /usr/sbin/nologin keysearcher
sudo install -d -o root -g root -m 0755 /opt/keysearcher /etc/keysearcher
sudo install -m 0755 keysearcher-linux-x86_64 \
  /opt/keysearcher/keysearcher-linux-x86_64
sudo install -m 0644 systemd/keysearcher-worker.service \
  /etc/systemd/system/keysearcher-worker.service
sudo install -m 0600 systemd/keysearcher-worker.env.example \
  /etc/keysearcher/worker.env
```

Edit `/etc/keysearcher/worker.env`. `KEYSEARCHER_SERVER` is the control-plane
URL. `KEYSEARCHER_WORKER_OPTIONS` contains ordinary worker arguments, without
shell operators. The example enables an admitted CPU, automatic GPU discovery
and one explicitly named FPGA. Remove CPU or GPU backends with the normal
client options, or repeat `--fpga` for more boards. On thinclient, retain
`max-tiles=5` on the FPGA configuration: six active tiles exceed its PCIe/card
power envelope and can reset and unprogram the FPGA.

The worker account must be able to open its configured devices. The example
unit adds the conventional `dialout` group for UARTs. Add the distribution's
GPU access group when its driver requires one. Prefer udev rules which grant a
specific device group over running the service as root.

Start and inspect the service with:

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now keysearcher-worker.service
systemctl status keysearcher-worker.service
journalctl --unit keysearcher-worker.service --follow
```

systemd creates `/var/lib/keysearcher` with mode 0700. The node identity and
each executor's durable assignment database survive service restarts there.
The worker remains running and requests further assignments after each completion.

A temporary control-plane outage does not require a service restart. Executors
continue their current assignments, checkpoint complete fibres, and retain
candidate and completion evidence in their state databases. They reconnect with
a bounded, jittered backoff and submit retained candidates before completion.
`Restart=on-failure` remains defence against process or host failures rather than
the normal response to an unavailable web service.

An executor exception is isolated to that executor. The worker closes and
recreates its backend after five seconds, then resumes its durable assignment
from the last complete-fibre checkpoint. Completing an assignment resets the
failure count. Three consecutive failures retain any affected checkpoint, ask
the remaining executors to abandon at their next durable boundary, and make the
process exit unsuccessfully so `Restart=on-failure` can reconstruct all runtime
and driver state.

The same failed-restart path protects synchronous backend calls. Startup,
diagnostic, benchmark and search operations have a 30-minute no-progress
deadline. When it expires, the worker requests abandonment, gives peer
executors 30 seconds to persist and report their current boundaries, then
terminates unsuccessfully. Vendor calls cannot be cancelled safely in-process,
so the service manager—not the wedged process—reconstructs the backend.

`systemctl stop` sends the first `SIGTERM`. The worker records the request in the
journal, finishes every assignment currently active, reports the results and then
exits successfully. The example allows 30 minutes for this drain, which is twice
the normal 15-minute work-unit target. If an operator needs to stop sooner, send a
second `SIGTERM` while the stop job is waiting:

```sh
sudo systemctl kill --kill-whom=main --signal=SIGTERM \
  keysearcher-worker.service
```

The second signal makes each executor stop at its next complete fibre boundary and
send a bounded, best-effort incomplete report so the server can reassign the work
immediately. If that report cannot reach the server, the local checkpoint remains
recoverable and the server will eventually recover the expired lease. At the
30-minute hard timeout systemd uses `SIGKILL`; that last resort cannot send a server
report, but the same durable recovery rules apply.

## Program an FPGA before starting the worker

This optional path supports the Xilinx Platform Cable USB II (`03fd:0008`). It
discovers the current USB bus and device numbers from sysfs, verifies the exact
bitfile SHA-256, and runs batch-mode iMPACT in the pinned ISE 14.7 container.
Only the selected USB device and read-only programming inputs enter the
container. Network access and Linux capabilities are disabled.

Install Docker, preload the ISE image, then install the helper, template unit,
configuration and bitfile:

```sh
sudo docker pull registry.philpem.me.uk/docker/ise-14.7@sha256:3dcce990d58d6b3425df412aaf4e7d81d76681798bc88093a58c16f5637b2349
sudo install -d -o root -g root -m 0755 \
  /usr/local/libexec/keysearcher /opt/keysearcher/fpga/bitstreams
sudo install -m 0755 systemd/program-xilinx-fpga \
  /usr/local/libexec/keysearcher/program-xilinx-fpga
sudo install -m 0644 systemd/keysearcher-fpga-program@.service \
  /etc/systemd/system/keysearcher-fpga-program@.service
sudo install -m 0644 \
  fpga/bitstreams/cmd05_fibre_ctrl1344_wavefront_250_clkgate_conservative_00020019.bit \
  /opt/keysearcher/fpga/bitstreams/
sudo install -m 0600 systemd/keysearcher-fpga-program.env.example \
  /etc/keysearcher/fpga-program-main.env
```

The `main` instance name is an operator label. For several programmers, create
one environment file and one unit instance per board. Set
`KEYSEARCHER_XILINX_USB_SERIAL` in each file to disambiguate identical cables.
Programming operations are serialized because legacy iMPACT installations do
not safely share their cable stack.

Test programming independently before adding it to the boot dependency:

```sh
sudo systemctl daemon-reload
sudo systemctl start keysearcher-fpga-program@main.service
journalctl --unit keysearcher-fpga-program@main.service
```

Install the supplied worker drop-in so a programming failure prevents worker
startup:

```sh
sudo install -d -o root -g root -m 0755 \
  /etc/systemd/system/keysearcher-worker.service.d
sudo install -m 0644 systemd/keysearcher-worker-fpga.conf.example \
  /etc/systemd/system/keysearcher-worker.service.d/fpga.conf
sudo systemctl daemon-reload
sudo systemctl enable keysearcher-fpga-program@main.service
sudo systemctl enable --now keysearcher-worker.service
```

The programming unit remains active after a successful run, so restarting only
the worker does not unnecessarily reconfigure the FPGA. To load a new image,
update the bitfile and digest together, then restart the programming unit
before the worker:

```sh
sudo systemctl stop keysearcher-worker.service
sudo systemctl restart keysearcher-fpga-program@main.service
sudo systemctl start keysearcher-worker.service
```

The worker still performs its normal FPGA positive and negative startup tests.
iMPACT success proves that configuration completed; the worker self-test proves
that the UART protocol and search datapath agree with the client.

## Validate local changes

Check unit syntax and review the effective dependency graph before deployment:

```sh
systemd-analyze verify \
  systemd/keysearcher-worker.service \
  systemd/keysearcher-fpga-program@.service
systemctl cat keysearcher-worker.service
systemctl list-dependencies keysearcher-worker.service
```
