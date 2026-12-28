# doca-high-freq-monitor-dsv4.1-flash-decode · EP16 monitor design

[Setup and usage](../README.md)

## Goal

Measure traffic on both GPU links and both physical network ports of each ConnectX-8 during a full decode replay. Keep all telemetry calls outside SGLang. The client supplies the replay boundaries. A timing-only SGLang benchmark can run without any telemetry code inside the server.

## Four monitored counters

| DOCA counter | Direction | Scope | ID construction | Bytes per count on Raplab |
|---|---|---|---|---:|
| `pcie_link_inbound_bytes` | GPU TX → CX8 | Each GPU-facing PCIe link | `0x1160000100000000 OR DPN` | 4 |
| `pcie_link_outbound_bytes` | CX8 → GPU RX | Each GPU-facing PCIe link | `0x1160000200000000 OR DPN` | 4 |
| `port_rx_bytes` | Network → CX8 | Each physical network port | `0x1020000100000000 OR local_port` | 1 |
| `port_tx_bytes` | CX8 → network | Each physical network port | `0x1140000100000000 OR local_port` | 1 |

These are the only four live counter types. The collector requests no payload-only or packet counters. Each adapter has two GPU links and two physical ports. Two directions per link and port yield **8 data IDs per CX8, 32 per host and 64 for EP16**.

```text
GPU-facing PCIe link                 CX8               Physical network port
GPU ── pcie_link_inbound_bytes  ──► ┌─────┐ ◄── port_rx_bytes ── network
GPU ◄── pcie_link_outbound_bytes ── └─────┘ ──► port_tx_bytes ── network
```

A physical port can serve several GPUs. The diagram shows the direction of each counter, without implying a one-to-one mapping. Keep the PCIe and network measurements separate because they can describe overlapping traffic.

## Control and data flow

```text
Benchmark client on 10.6.142.5
  restore HiCache and encode requests
  START ───────► controller ──┬── local host agent ──────► 4 CX8 PF0 collectors
                              └── SSH to 10.6.142.6 ────► 4 CX8 PF0 collectors
  wait for all eight READY acknowledgments
  release requests ─── warmup ─── full batch ─── drain
  STOP ────────► final bulk read on every device, stop, flush, acknowledge
  read benchmark statistics separately
```

One persistent collector per physical adapter uses DOCA Telemetry Diag. Each host agent translates START to SIGUSR1, STOP to SIGUSR2 and shutdown to SIGTERM. Signals are consumed in the main loop. No I/O occurs in a signal handler. The agent waits for each child before acknowledging a transition. On loss of control input it shuts down its own collectors. The collector acquires normal ownership only. It reapplies configuration after each stop. Each start selects a new numbered CSV. The run ledger associates the sequence with the client replay.

## Sampling

| Property | Choice |
|---|---|
| Mode | Repetitive, no synchronized start, no counter clearing |
| Requested hardware period | 1,000,000 ns |
| Buffer per adapter | 1,024 samples, about 1.024 seconds |
| CPU retrieval | Absolute monotonic deadlines every 500 ms and a final read before stop |
| Format | 64-bit cumulative values, sequence ID and device RTC timestamps |
| GPU PCIe links | Two total counters per downstream link, two GPU links per CX8 |
| Network | RX and TX byte counters per physical port, local ports 0 and 1 |
| Timing boundary | Client START and STOP around the whole replay, independent of `step_cpu_ms` |

Match each GPU endpoint's parent bridge to the PCIe links from mlxlink. Confirm the PCIe depth, index and node (DPN) for each link. GPU order and mlx5 device numbering differ. Record PF0 BDF, GPU index, bridge, DPN, firmware and hostname in the output. Use each physical adapter once. The two functions expose the same switch.

Encode the PCIe selector as `DPN = (depth << 16) | (index << 8) | node`. Network ports use firmware-local indices 0 and 1. The raw CSV stores the sequence ID, earliest RTC timestamp and sampling skew, then the two PCIe readings for link 0, the two for link 1, and RX/TX for ports 0 and 1. The host agent records the four counter names and the mapping in `topology.json`.

## Rate calculation

For consecutive samples, use the actual difference in CX8 RTC nanoseconds. Each device has its own clock. Do not treat RTC values as Unix timestamps. A sequence gap, DOCA skipped read, invalid period or incomplete coverage flags the adapter capture. The report suppresses invalid rates. A zero delta on an otherwise valid counter means no activity was observed during that interval.

```text
PCIe delta        = (current_count - previous_count) mod 2^32
PCIe total GB/s   = 4 × sum(PCIe deltas) / sum(elapsed ns)
Network delta     = current_bytes - previous_bytes
Network GB/s      = sum(network deltas) / sum(elapsed ns)
```

Calculate each direction independently. Averages use the entire capture duration. P90 uses the distribution of individual interval rates. PCIe totals include transaction overhead. They cannot isolate application payload or the traffic from an individual kernel.

The [calibration experiment](../data/calibration-validation/CALIBRATION.md) measured 4.00022 bytes per inbound count and 3.99999 per outbound count. Only apply the four-byte conversion when the hostname, adapter BDF and firmware match [raplab.json](../config/raplab.json). For an unmatched device, retain raw PCIe counts and report Gcount/s. Network port counters already count bytes.

The PCIe totals can wrap multiple times within one 500 ms retrieval period. Correct the delta between adjacent hardware samples before summing. The analyzer accepts a 32-bit rollover only for positive intervals up to 1.5 ms with an unsigned difference at most 2²⁶ counts. These limits come from the Raplab measurements. A decrease in a network byte counter invalidates its rate.

## Validation

1. Verify both hosts, mapping and DOCA access. Exercise two capture cycles and check the restart, sequence, clock deltas and data files.
2. Reuse the GPI W4A8 real-acceptance recipe for DP16 EP16 with two eight-GPU hosts, 8,192 input tokens and 1,024 output tokens. Use C16, C64 and C512, fixed C512 placement with 32 redundant experts, original packed NoSync, Humming, DSpark 5, HiCache, automatic clocks and no profiler.
3. For each C, alternate the order within two pairs, off/on then on/off. Keep the weights loaded. Require the same prompt hashes, verified KV hits and complete replies. The client triggers monitoring after staging, before requests, and requests a final read after the last reply. Both startup and drain traffic are included. File transfer and analysis happen outside the replay.
4. Require eight CSVs per monitored replay and none for controls. Check monotonic timestamps, sample continuity, DOCA skipped status, measured period, coverage and counter changes. Report any invalid window separately. Never fill gaps with zeros.
5. Compare pooled mean and P90 step duration between arms using the original 39 full-batch intervals per replay, independently of telemetry. Positive (on/off − 1) × 100 means slower. Report actual acceptance and output throughput. Two pairs can flag large problems but cannot prove sub-percent overhead.

## References

- [NVIDIA DOCA Telemetry Diag 3.1](https://networking-docs.nvidia.com/doca/archive/3-1-0/doca-telemetry-diag)
- [Raplab benchmark guide](../../DeepSeek-V4.1-Flash-1017-EP8-EP16-GPI-W4A8-Real-Acceptance-Reproduction-Guide.html)
- [Prior local CX8 calibration](../../../doca/telemetry/PCIe-results.md)

## Compatibility and validation evidence

The [two-host smoke test](../data/four-counter-smoke/RESULTS.md) used the four-counter collector. Two cycles produced 16 adapter traces and 40,048 samples with no gaps or skipped reads. The [viewer](../data/four-counter-smoke/timeline.html) has one PCIe chart and one network chart per adapter.

The original [EP16 validation](../data/ep16-calibrated/RESULTS.md) also collected payload-only selectors. One stayed flat on 2 of 16 GPUs and the other on all 16. The offline reader still accepts those archived files. New captures cannot enable those selectors. The original benchmark timing comparison belongs to that earlier capture configuration.

## Perfetto export and time alignment

The head exports one native protobuf trace per monitored replay after collection. This requires complete data from all eight calibrated adapters. The trace preserves every adjacent sample interval, including idle intervals. The four selected series per link and port pair are also available from older captures. The exporter ignores their extra payload selectors.

Each host contains four CX8 groups. Each group has a capture slice and eight counter tracks. The capture slice gives the valid time span for its counters. The GPU labels follow the pinned .5 and .6 launch order. The network labels use the physical adapter and local port because a port can carry traffic for several ranks.

A reading at time t[i] is the average for [t[i], t[i+1]). The PCIe calculation uses the checked 32-bit delta times four and network counters use the byte delta. Dividing bytes by RTC nanoseconds gives decimal GB/s. The last measured interval ends at the capture slice boundary. No zero or duplicate value is appended. A processor should limit each track to its own slice when computing time-weighted means.

### Clock model

The hardware cadence is about 1 ms. The relative timing between adapters is less certain. The Diag RTC on each adapter, the host monotonic clock and the PTP device clock have separate time origins. No hardware clock is changed. The exporter applies a constant shift to each device and preserves all original elapsed intervals.

- **Archived captures** use relative starts. On each host, the first collector to report its local start defines zero. Preserve local start differences and align the two host zeros. The inter-host delay is unknown. The recorded START acknowledgment time describes the control window only.
- **New captures** record the last returned sample ID and the host monotonic clock around each existing bulk read in a sibling .anchors file. Seven ping exchanges over the existing SSH stream before START and after STOP estimate the worker-to-head clock offset. Use the shortest round trip in each set and average the two offsets. No clock exchanges occur during a monitored replay.
- **Offset estimation** assumes the last returned sample was current to within one sample period plus the within-sample skew at some point during the read. For each read, subtract the sample's elapsed RTC time from both ends of the query window and extend its lower end by one period plus skew. Use the midpoint of the intersection across reads. Shift all adapters by the earliest estimated first sample.
- **Diagnostics** in perfetto/alignment.csv include the intersection half-width, half the larger selected host round trip, change in host offset, maximum skew and START acknowledgment time, all in ns. A positive bracket_gap_ns signals conflicting windows. In this case, the exporter uses the midpoint across the gap and leaves half_width_ns empty. Treat such alignment as unreliable. Queueing, firmware delay, clock drift and asymmetric SSH timing can introduce additional error. These are diagnostic estimates, not guarantees.

Use the traces to compare sustained bandwidth and bursts. Avoid inferring sub-millisecond packet ordering, a per-rank communication dependency, or exact decode step boundaries. Traffic includes the entire replay and any other activity on these physical links.

### Validation

Perfetto Trace Processor v60.0 imported [six archived EP16 traces](../data/ep16-calibrated/perfetto/verified.csv) and [two new passive smoke traces](../data/perfetto-smoke-01/perfetto/verified.csv). Each had 64 counter tracks and all eight capture slices. The six EP16 files contain 8,334,816 rate observations. Every track's duration and interval count matched the audited CSVs. The maximum time-weighted mean difference was below 6 × 10⁻¹⁵ GB/s. Across the two passive cycles the estimated device offset windows had half-widths of 0.48–2.17 ms, even though the sample period was about 1 ms. This test validates data collection and export. It does not measure the change in inference overhead.
