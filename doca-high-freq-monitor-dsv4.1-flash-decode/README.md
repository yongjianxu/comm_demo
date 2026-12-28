# doca-high-freq-monitor-dsv4.1-flash-decode

Monitor GPU PCIe and network bandwidth during SGLang EP16 staged decode with ConnectX-8 DOCA Telemetry Diag.

[Design and measurement boundaries](docs/DESIGN.md) · [Calibrated EP16 timeline](data/ep16-decode-8k-1k-c16-c64-c512/timeline.html) · [Perfetto traces](data/ep16-decode-8k-1k-c16-c64-c512/perfetto/)

The monitor runs on Raplab 10.6.142.5 and 10.6.142.6. Each CX8 records exactly four counter types. The two GPU-facing PCIe totals are `pcie_link_inbound_bytes` and `pcie_link_outbound_bytes`. The two physical network totals are `port_rx_bytes` and `port_tx_bytes`. Sampling is hardware timed at 1 ms. The collector retrieves samples every 500 ms. SGLang needs no changes. The code assumes four dual-port CX8 devices and eight GPUs per host. The two hosts need compatible DOCA libraries and the same executable ABI.

## Project layout

Run commands from the project root. New captures use `data/`. The published archive contains six Perfetto traces and two self-contained HTML timelines. Git ignores new captures by default.

| Directory | Contents |
|---|---|
| [src/](src/) | DOCA collector, GPUDirect probe, Python commands, benchmark integration and HTML viewer template |
| [docs/](docs/) | [Monitor design, calibration and clock alignment](docs/DESIGN.md) |
| [config/](config/) | [Raplab device and firmware calibration](config/raplab.json) |
| `data/` | Working directory created for new runs |
| [data/ep16-decode-8k-1k-c16-c64-c512/](data/ep16-decode-8k-1k-c16-c64-c512/) | Raplab EP16 real decode, 8,192 input and 1,024 output tokens, GPI W4A8 |
| [tests/](tests/) | Python regression tests and the optional browser check |
| build/ | Compiled collector and calibration probe |
| .perfetto-deps/ | Optional local Perfetto packages and Trace Processor |

## Build and check

Run on .5 with access to DOCA, mlxlink, the GPU devices and noninteractive SSH to .6. The C compiler, pkg-config, DOCA Telemetry Diag 3.1 and DOCA Common development files are needed on .5. Collection uses the Python 3.10 standard library, ssh, scp and rsync. The [Perfetto exporter](#perfetto-traces) uses two additional Python packages on .5.

```bash
cd /root/xuyj/all/doca-high-freq-monitor-dsv4.1-flash-decode
make
make test
run="data/smoke-$(date -u +%Y%m%dT%H%M%SZ)"
python3 src/monitor.py "$run" --cycles 2 --seconds 2.5
python3 src/report.py "$run"
```

Use a new output directory for every launch. One monitor owns the devices at a time. Do not run smoke and the benchmark together. No force-ownership option is used.

## Manual start and stop

Start one supervisor on .5. Leave this terminal open until it exits. The host agents stay initialized between replays.

```bash
python3 src/control.py serve data/session-01
```

Run the following from another terminal in this directory. Wait for READY before releasing traffic. Wait for DONE before the next start. Labels must be unique within the run.

```bash
python3 src/control.py status data/session-01
python3 src/control.py start data/session-01 c64-r1
# Run a workload here.
python3 src/control.py stop data/session-01
python3 src/control.py start data/session-01 c64-r2
# Run the next replay here.
python3 src/control.py stop data/session-01
python3 src/control.py quit data/session-01
```

After the supervisor exits, run `python3 src/report.py data/session-01`. The controller copies the worker traces back during shutdown. If transfer is interrupted, the remote scratch directory is recorded in `worker-dir`. Fetch its worker subdirectory into the run folder. Keep the original scratch space until recovery is complete. The remote copy contains only the collector, host agent and host capture files.

## Use from Python

Run the client with `PYTHONPATH=src python3 your_client.py` from the project root.

```python
from monitor import Monitor

with Monitor('data/campaign-01') as monitor:
    for label in ('c16-r1', 'c16-r2'):
        # Restore the prompt KV and prepare all requests here.
        monitor.command(label)
        try:
            run_decode_and_wait_for_all_responses()
        finally:
            monitor.command(None)
```

The benchmark integration in bridge.py uses a private local Unix socket so the per-replay client can contact the same supervisor. The only events on this socket are start and stop. There is no telemetry request per decode step.

## EP16 validation

The reproduction uses the existing [staged-decode assets](../deepseek-sla-benchmark/gin-network-20261221T0859Z/gpi-real-acceptance-1228/sweep.py), pinned container, local weights and persistent KV on both nodes. The script prepares an isolated copy of the launcher and the client. The controllers check the shared queue lock, free GPUs, NCCL 2.32.7 with SPCX GPI, W4A8, real routing, Humming, numerical agreement and CUDA graph coverage before testing. The server stays loaded across all 12 replays. The first and fourth runs at each C use no sampling. The second and third runs use the monitor.

```bash
cd /root/xuyj/all/doca-high-freq-monitor-dsv4.1-flash-decode
make
run="data/ep16-$(date -u +%Y%m%dT%H%M%SZ)"
python3 -B src/validate_run.py prepare "$run"
cat "$run/manifest.json"
umask 077
python3 -Bu src/validate_run.py run "$run" >"$run/queue.log" 2>&1
cat "$run/RESULTS.md"
```

Use a short run name to stay within the Unix socket path limit. The launcher uses a unique container prefix and checks each node before launch. Keep the generated directory private. It holds model runtime artifacts, a transient local credential, client prompts and output data. The temporary key is created after staging the worker assets and removed on normal exit. To stop at a controller checkpoint, create an empty STOP file under the chosen run folder. Progress is in status.txt, recovery/progress.txt, queue.log and resume-id6/job.log. A failed replay remains visible in the ledger. The report fails closed on missing, invalid or unpaired data. Rebuild a completed report with `python3 src/report.py "$run"`.

## Output guide

For a standalone run, use the selected directory. For the EP16 launcher, telemetry files are under the telemetry subdirectory.

| File | Contents |
|---|---|
| head/topology.json and worker/topology.json | GPU index, PCIe bridge, DPN, firmware and adapter mapping |
| head/ or worker/ → mlx5_N/0001.csv | Raw counters for cycle 1 on PF0, with RTC ns, skew and sequence IDs |
| head/ or worker/ → mlx5_N/0001.anchors | Last sample and monotonic query times per bulk retrieval in new captures |
| replays.jsonl | Cycle and replay label with start/stop timestamps and worker clock estimates in new captures |
| head/events.jsonl and worker/events.jsonl | READY records contain cycle, actual configured period and host monotonic start in ns. DONE records contain cycle, row count, skipped-read count, read count and host monotonic end in ns |
| quality.csv | One row per capture, measured period, continuity, coverage, within-sample skew and control timing |
| gpu-links.csv | Raw deltas, rollover counts, per-GPU mean and P90 total GB/s for calibrated devices |
| network-ports.csv | Per-port mean and P90 rates in decimal GB/s |
| RESULTS.md | Summary and limitations |
| replays.csv and comparison.csv | EP16 client validation only. Measured step metrics and paired-arm comparison |

The CSV order for GPU link 0 and 1 comes from the links array in each adapter's topology entry. Port numbers refer to firmware local ports. Do not infer ownership of a physical network port from a link index. Rates use elapsed device time. Aggregate bandwidth covers the whole client replay, including warmup and drain. STEP metrics use only the benchmark's timed intervals. Inspect quality.csv before using rates. The reader corrects near-boundary rollover of the 32-bit PCIe totals between successive samples. Other decreases remain unconverted. Physical network traffic, GPU PCIe traffic and host traffic may overlap.

## Perfetto traces

Open the [trace folder](data/ep16-decode-8k-1k-c16-c64-c512/perfetto/). In [Perfetto](https://ui.perfetto.dev), select **Open trace file** and choose a local .pftrace file. For example, start with [C64 replay 2](data/ep16-decode-8k-1k-c16-c64-c512/perfetto/0003-8192-c64-r2.pftrace). Expand the host and CX8 groups. A search for `R08 GPU0` locates rank 8 on the worker. The 64 tracks retain the original 1 ms intervals.

| Tracks | Labels and interpretation |
|---|---|
| 32 GPU PCIe | Rank 0–7 on .5 and 8–15 on .6 in this launch. TX leaves the GPU and RX enters the GPU. Both include PCIe overhead. |
| 32 network | RX and TX on 16 physical ports, identified by host, PF0 and local port. A port can serve multiple GPUs. |

The measurements cover the entire monitored replay. Each adapter's capture slice bounds its valid readings. For new captures, consult `perfetto/alignment.csv` and the [clock model](docs/DESIGN.md#clock-model) before comparing timing across devices. The archived traces use approximate relative starts. New captures use software estimates. Neither method establishes sub-millisecond ordering.

Install the exporter dependencies once on the reporting host. The collector and worker need no additional packages. With dependencies installed, `report.py` exports traces automatically for complete calibrated captures. The export, verification and timeline commands below require a run with its raw CSVs. Set `$run` to that run directory. The published archive is for viewing only. Download `timeline.html` and open it in a browser to view the calibrated data offline.

```bash
cd /root/xuyj/all/doca-high-freq-monitor-dsv4.1-flash-decode
python3 -m pip install --target .perfetto-deps -r requirements-perfetto.txt
python3 src/export_perfetto.py "$run"
```

The perfetto directory contains one trace per monitored replay, index.md, manifest.json with track names and interval counts, and alignment.csv. Controls with the monitor off have no trace. The JSON file describes the tracks. Open the binary .pftrace file in Perfetto.

Optional validation reads the files locally with Trace Processor. The first command downloads the pinned processor if needed. The check verifies track labels, counts, duration, units, import errors and time-weighted mean GB/s against the GPU and port CSVs. It writes `perfetto/verified.csv` in the run directory.

```bash
shell=$(HOME="$PWD/.perfetto-deps" PYTHONPATH=.perfetto-deps python3 -c 'from perfetto.trace_processor.platform import PlatformDelegate; print(PlatformDelegate().get_shell_path(None))' | tail -n 1)
python3 src/verify_perfetto.py "$run" "$shell"
```

## Interactive time series

After running report.py, build a self-contained HTML viewer. It runs offline and reads no external assets.

```bash
python3 src/timeline.py "$run"
```

Open [the calibrated EP16 viewer](data/ep16-decode-8k-1k-c16-c64-c512/timeline.html) for bandwidth in GB/s. The [original uncalibrated timeline](data/ep16-decode-8k-1k-c16-c64-c512/timeline-uncalibrated.html) covers the same six replays. Choose a replay, host and CX8. The upper chart shows the two GPU-facing paths. The last chart shows both physical network ports. New captures show two charts. Older archives may also show a payload chart. Uncalibrated devices show total rates in Gcount/s. The viewer combines adjacent original samples into at most 800 display intervals per trace. Each bin retains the total byte count divided by its actual duration. The original 1 ms readings stay in CSV. Time zero is local to the selected adapter. The device RTC is independent of the server's decode timing.

## Verified PCIe mapping on both hosts

| Host-local GPUs | CX8 PF0 | PF0 address | GPU-facing DPNs in GPU order |
|---|---|---|---|
| 0, 1 | mlx5_2 | 0000:03:00.0 | 3/0/0, 3/0/1 |
| 2, 3 | mlx5_0 | 0000:73:00.0 | 3/0/0, 3/0/1 |
| 4, 5 | mlx5_6 | 0000:83:00.0 | 3/0/0, 3/0/1 |
| 6, 7 | mlx5_4 | 0000:f3:00.0 | 3/0/0, 3/0/1 |

The agent rediscovers these assignments at launch. It rejects an incomplete mapping. If the hardware changes, inspect topology.json before using the results.


## Calibration procedure

The collector always requests the same four counter types. The former payload switch has been removed. The report and viewer can still read archived captures with extra columns.

Use [fit.py](src/fit.py) to generate [raplab.json](config/raplab.json) from two independent sets of transfers. The test requires idle GPUs, CUDA headers and runtime, libibverbs, peer-memory support, the GPU-local RoCE interfaces and GID index 3. It uses temporary registered GPU and host buffers on both hosts, a self-connected queue pair per GPU and no traffic between nodes for the data transfers. SSH carries control messages and files. Exit other collectors first. Use fresh output directories.

```bash
cd /root/xuyj/all/doca-high-freq-monitor-dsv4.1-flash-decode
make collector probe
python3 src/calibrate.py data/fit-02
python3 src/calibrate.py --holdout data/check-02
python3 src/fit.py data/fit-02 data/check-02
cat data/check-02/CALIBRATION.md
```

The holdout directory contains `CALIBRATION.md`, `by-size.csv` and `per-gpu.csv`. The conversion is gated by hostname, PF0 address and firmware. Check these after hardware changes. The idle subtraction is used only in the calibration experiment. A production trace includes all measured traffic.

Use `python3 -B src/reprocess.py "$run" data/ep16-reprocessed` to recompute an existing EP16 report in a new directory without launching inference. Preserve the source directory because the new directory links to its raw captures and benchmark records.
