# Suite A Results Analysis — Baseline Memory Tiers & Workload Scaling

## Experiment Overview
- **Manifest:** [suite-a.json](../experiments/cases/suite-a.json) (`15` runs).
- **Architecture:** Monolithic `NoncoherentXBar` (`xbar`) baseline with Configuration A (`DSP + NPU + MCU`)
- **Fixed controls:** NPU `max_outstanding = 8` and a tile size of `16` for both AI kernels. All runs use a `32 MiB` address range to fit large GEMM with the same tile size as default GEMM.
- **Sweep Axes:**
  - **Memory targets:** `SimpleMemory` (idealized shared memory), `DDR4`, and `HBM2`
  - **Workloads:** `Synthetic` as a reference, plus default and large presets for `Convolution` and `GEMM`. Compare sizes within each kernel and memory target.
- **Recommended Report Figures:**
  - `pt1-01-suite-a-npu-throughput-ot8.png` — Suite A throughput across the three memory targets at fixed `OT = 8`.
  - `pt1-02-memory-tiers-npu-throughput.png` — Separate Memory & HBM2 study at `OT = 32` using Synthetic, large Convolution, Attention, and large GEMM.

---

## Performance Target Evaluation

### PT-1 — Maximize NPU Bandwidth Across Memory Tiers
Suite A measures how throughput changes with workload and memory type on the monolithic baseline at fixed NPU concurrency.

| Workload | Size | `SimpleMemory` (GB/s) | `DDR4` (GB/s) | `HBM2` (GB/s) | `HBM2` vs. `DDR4` |
|---|---:|---:|---:|---:|---:|
| `Synthetic` | reference | `11.57` | `7.49` | `6.83` | `-8.7%` |
| `Convolution` | default | `7.14` | `5.59` | `4.61` | `-17.5%` |
| `GEMM` | default | `10.75` | `7.36` | `5.23` | `-28.9%` |
| `Convolution` | large | `6.74` | `5.55` | `4.17` | `-24.8%` |
| `GEMM` | large | `11.17` | `7.96` | `5.22` | `-34.4%` |

Key takeaways:
- **`SimpleMemory` gives the highest measured throughput** in every case (`6.74–11.57 GB/s`) and provides an idealized reference for the DRAM targets.
- **DDR4 leads HBM2 at both sizes** for both AI kernels. Increasing Convolution size lowers HBM2 throughput from `4.61` to `4.17 GB/s`. Increasing GEMM size raises DDR4 throughput from `7.36` to `7.96 GB/s`, while HBM2 stays near `5.22 GB/s`.
- **Suite B sweeps NPU concurrency** to see when HBM2 can overtake DDR4 and how higher OT affects DSP and MCU tail latency. **Suite C fixes OT at 32** and varies chiplet link bandwidth and request and response queue depths.

### PT-2 — Baseline Background DSP & MCU Latency Context
- On `SimpleMemory`, DSP and MCU p95 read latency are `33 ns` for every workload.
- At fixed `OT = 8`, moving from default to large raises DSP p95 from `93–94 ns` to `143–154 ns` on DDR4, and from `208–244 ns` to `257–258 ns` on HBM2. MCU p95 also rises in three of the four DRAM size comparisons and falls from `217 ns` to `186 ns` for DDR4 GEMM.

### PT-4 — Transaction Integrity
- **Suite A (`15/15` runs)** passed native data verification with `2,126,160` requests accepted and completed.

### PT-5 — Simulation Runtime
- **Suite A (`15` runs)** used `16.77 s` total host wall time (`0.47–4.73 s` per run) and simulated `15.88 ms` of 1 GHz chip execution time.

## Separate Memory & HBM2 Study

The 24-run [Memory & HBM2 study](../experiments/cases/memory-hbm-study.json) uses `OT = 32` with its own workload presets. Its monolithic crossbar chart (`pt1-02`) shows HBM2 ahead of DDR4 for all four workloads in that study. The study completed `2,597,376` accepted requests, passed data verification in all runs, and used `37.97 s` of host wall time to simulate `17.37 ms` of chip time.
