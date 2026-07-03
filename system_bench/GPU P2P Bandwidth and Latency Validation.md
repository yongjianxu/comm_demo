# GPU P2P Bandwidth & Latency validation

## NOTE: It is a validation method. not a performance report. This system is not optimized

Date: 2026-07-03

## Environment

| Item | Value |
|---|---|
| GPUs | 8 × NVIDIA Graphics Device |
| Driver | 580.95.05 |
| CUDA (runtime/driver) | 13.0 |
| Interconnect | **PCIe only — no NVLink** |
| Tool used | **Prebuilt** `nvbandwidth v0.8` — the binary already bundled with DCGM at `/usr/libexec/datacenter-gpu-manager-4/plugins/cuda13/nvbandwidth`. Used as-is; **not compiled or recompiled**. |

### Topology (`nvidia-smi topo -m`)

- GPU0–GPU3 on NUMA node 0; GPU4–GPU7 on NUMA node 1.
- GPU0↔GPU1: same PCIe switch (`PXB`).
- GPU0↔GPU2: same NUMA node, extra switch hop (`NODE`).
- GPU0↔GPU7: cross-socket, across NUMA nodes (`SYS`).

## Steps

```bash
# 1. Confirm GPUs and interconnect topology
nvidia-smi -L
nvidia-smi topo -m

# 2. Point a variable at the PREBUILT nvbandwidth binary (bundled with DCGM).
#    No build/compile step — the shipped binary is used directly.
NVB=/usr/libexec/datacenter-gpu-manager-4/plugins/cuda13/nvbandwidth

# 3. List available testcases (to pick the D2D bandwidth/latency ones)
$NVB -l

# 4. Define the testcases: CE + SM bandwidth (read/write) and SM latency
TESTS="device_to_device_memcpy_read_ce device_to_device_memcpy_read_sm \
       device_to_device_memcpy_write_ce device_to_device_memcpy_write_sm \
       device_to_device_latency_sm"

# 5. Run each pair in isolation via CUDA_VISIBLE_DEVICES.
#    Only the two selected GPUs are visible, producing a 2x2 matrix where
#    visible dev 0 = physical GPU0 and visible dev 1 = the peer GPU.
CUDA_VISIBLE_DEVICES=0,1 $NVB -t $TESTS   # GPU0 <-> GPU1
CUDA_VISIBLE_DEVICES=0,2 $NVB -t $TESTS   # GPU0 <-> GPU2
CUDA_VISIBLE_DEVICES=0,7 $NVB -t $TESTS   # GPU0 <-> GPU7
```

Notes:

- Bandwidth: `cuMemcpyAsync` = **CE** (copy engine); copy kernel = **SM**.
- Latency: **SM-only** — there is no CE latency testcase. The single SM pointer-chase
  latency applies to the pair regardless of copy engine.
- All values are medians of 3 samples. Bandwidth in GB/s, latency in ns.

## Results

### GPU0 ↔ GPU1 (same PCIe switch — `PXB`)

| Direction | CE bandwidth (GB/s) | SM bandwidth (GB/s) |
|---|---|---|
| GPU0 reads from GPU1 | 52.28 | 50.50 |
| GPU0 writes to GPU1 | 52.16 | 41.80 |

Latency (SM pointer-chase): **≈ 899 ns**

### GPU0 ↔ GPU2 (same NUMA node, extra hop — `NODE`)

| Direction | CE bandwidth (GB/s) | SM bandwidth (GB/s) |
|---|---|---|
| GPU0 reads from GPU2 | 52.14 | 50.43 |
| GPU0 writes to GPU2 | 52.17 | 41.78 |

Latency (SM pointer-chase): **≈ 1447 ns**

### GPU0 ↔ GPU7 (cross-socket, cross-NUMA — `SYS`)

| Direction | CE bandwidth (GB/s) | SM bandwidth (GB/s) |
|---|---|---|
| GPU0 reads from GPU7 | 38.87 | 45.24 |
| GPU0 writes to GPU7 | 38.58 | 30.04 |

Latency (SM pointer-chase): **≈ 1548 ns**

## Observations

- **Bandwidth and latency track topology cleanly:**
  same switch (`PXB`) > same NUMA (`NODE`) > cross-socket (`SYS`).
  Latency tiers: ~899 ns → ~1447 ns → ~1548 ns.
- These are PCIe P2P numbers; they are far below what NVLink would deliver, because this
  machine has no NVLink.

## Caveat

There is **no CE latency figure** — only SM pointer-chase latency is available.
Measuring CE-path latency would require a different tool.
