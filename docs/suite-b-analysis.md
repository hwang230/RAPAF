# Suite B Results Analysis — NPU Concurrency (`max_outstanding`) Sweep

## Experiment Overview
- **Manifest:** `experiments/cases/suite-b.json` (`96` runs)
- **Architectures:** Monolithic `xbar` vs. two-die `chiplet_naive` (`16 GiB/s`, `5 ns` link delay) under Configuration A (`DSP + NPU + MCU`)
- **Sweep Axes:**
  - **NPU concurrency (`npu.max_outstanding`, OT):** `1, 4, 8, 16, 32, 64, 128, 256`
  - **Workloads:** `Convolution`, `Attention`, `GEMM`
  - **Memory targets:** `DDR4` and `HBM2`
- **Recommended Report Figures:**
  - `suite-b-ot-tradeoff.png` — NPU payload throughput, DSP p95, and MCU p95 across the same OT sweep for all three kernels.
  - `pt1-05-suite-b-ot-npu-knee.png` — NPU payload throughput scaling across `OT = 1..256` (`GEMM`, `DDR4` & `HBM2`, `xbar` vs. `chiplet`)
  - `pt2-01-suite-b-ot-dsp-p95.png` — Background DSP `p95` read latency across `OT = 1..256` *(pairs directly with `pt1-05`)*
  - *(Optional)* `pt1-06-suite-b-peak-ot-npu-bars.png` — Peak NPU payload throughput across all 6 Suite B `(workload × memory)` slices

---

## Performance Target Evaluation

### PT-1 — Maximize NPU Bandwidth & Identify the Saturation Knee
Suite B sweeps `npu.max_outstanding` from `1` to `256` to measure the throughput and tail latency tradeoff. Each OT series holds its kernel, memory target, and architecture fixed.

| `GEMM` Concurrency (`OT`) | `DDR4 xbar` NPU (GB/s) | `DDR4 chiplet` NPU (GB/s) | `HBM2 xbar` NPU (GB/s) | `HBM2 chiplet` NPU (GB/s) |
|---:|---:|---:|---:|---:|
| `1` | `1.49` | `0.93` | `1.09` | `0.76` |
| `4` | `5.07` | `3.46` | `3.03` | `2.83` |
| `8` | `7.36` | `5.97` | `5.23` | `3.87` |
| `16` | `8.00` | `7.68` | `8.36` | `6.84` |
| **`32` (Knee)** | **`9.00`** | **`8.32`** | **`9.83`** | **`9.05`** |
| `64` | `9.76` | `8.73` | `10.10` | `9.26` |
| `128` | `9.75` | `8.73` | `10.13` | `9.26` |
| `256` | `9.75` | `8.73` | `10.13` | `9.26` |

Key takeaways:
- **Throughput approaches its plateau by `OT = 32`:** In the GEMM table, the NPU reaches `9.83` of `10.13 GB/s` on the HBM2 crossbar, `9.05` of `9.26 GB/s` on the HBM2 chiplet, and `8.32` of `8.73 GB/s` on the DDR4 chiplet.
- **Flat plateau beyond `OT = 64`:** Increasing `OT` from `64` to `128` or `256` produces virtually **zero** additional NPU bandwidth (`< 0.1 GB/s` change) because the downstream memory channels are already saturated.
- **HBM2 reaches higher peak throughput than DDR4 in every kernel and architecture pair.** The crossover depends on the configuration. For GEMM at `OT = 16`, HBM2 leads DDR4 on the crossbar (`8.36` vs. `8.00 GB/s`), while DDR4 leads HBM2 on the chiplet (`7.68` vs. `6.84 GB/s`).
- **Chiplet bandwidth penalty stays bounded:** At the `OT = 32` knee, the `5 ns` two-die `chiplet_naive` link retains **`92%–99%`** of monolithic `xbar` NPU throughput across `Convolution`, `Attention`, and `GEMM`.

### PT-2 — Minimize DSP & MCU Tail Latency Under Rising NPU Concurrency
Pairing `pt2-01` directly alongside `pt1-05` exposes the cost of pushing NPU concurrency past the `OT = 32` saturation knee:

| Workload · Memory (`xbar` / `chiplet`) | `DSP p95` at `OT = 32` (ns) | `DSP p95` at `OT = 256` (ns) | `MCU p95` at `OT = 32` (ns) | `MCU p95` at `OT = 256` (ns) |
|---|---:|---:|---:|---:|
| `GEMM · DDR4` (`xbar` / `chiplet`) | `172` / `195` | `272` / `255` | `259` / `307` | `379` / `496` |
| `GEMM · HBM2` (`xbar` / `chiplet`) | `246` / `260` | `437` / `313` | `244` / `352` | `403` / `309` |
| `Conv · DDR4` (`xbar` / `chiplet`) | `145` / `164` | `171` / `167` | `360` / `172` | `375` / `360` |
| `Conv · HBM2` (`xbar` / `chiplet`) | `190` / `183` | `380` / `281` | `200` / `263` | `658` / `476` |
| `Attn · DDR4` (`xbar` / `chiplet`) | `163` / `174` | `141` / `198` | `231` / `288` | `471` / `588` |
| `Attn · HBM2` (`xbar` / `chiplet`) | `248` / `177` | `296` / `237` | `288` / `370` | `607` / `293` |

Key takeaways:
- **Severe tail-latency inflation past `OT = 32`:** Pushing `OT` from `32 → 256` yields almost no bandwidth benefit, yet inflates `DSP p95` read latency by up to **`1.8×–2.0×`** (`246 → 437 ns` on `GEMM HBM2 xbar`; `190 → 380 ns` on `Conv HBM2 xbar`) and pushes `MCU p95` control latency as high as `588–658 ns` due to deep queueing at the shared memory controller.
- **Natural pacing effect of the chiplet link at extreme `OT`:** At `OT = 128–256` on `HBM2`, `chiplet_naive` actually exhibits lower `DSP p95` than monolithic `xbar` (`313` vs. `437 ns` on `GEMM`; `281` vs. `380 ns` on `Conv`) because the finite die-to-die link buffers prevent the NPU from flooding the HBM2 controller queue as aggressively as an unconstrained monolithic crossbar.
- **Operating point fixed for Suite C:** At **`OT = 32`**, each series reaches `91.6–99.7%` of its measured peak throughput. Raising OT to `64` increases at least one of DSP or MCU p95 in `11 of 12` series. Suite C holds OT at 32 while sweeping chiplet link parameters.

### PT-4 — Transaction Integrity
- **Suite B (`96/96` runs):** `100%` pass rate (`verification_passed = 1`), `1,248,768` transactions accepted and completed (`accepted == completed`), and `0` dropped packets across all concurrency levels up to `OT = 256`.

### PT-5 — Simulation Runtime
- **Suite B (`96` runs):** Completed in **`78.91 s`** (`1.32 min`) total host wall time (`~0.82 s` mean per run) to simulate **`17.67 ms`** of 1 GHz chip execution time.
