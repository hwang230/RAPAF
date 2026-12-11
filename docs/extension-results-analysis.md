# Extension Results Analysis: New Runs vs Previous Experiments

This document compares the first `gem5.opt` runs of the four modular extensions against the earlier Suite A, B and C results (`docs/suite-a-analysis.md`, `docs/suite-b-analysis.md`, `docs/suite-c-analysis.md`). All numbers come from real simulations. Nothing here is a model estimate unless stated.

## Provenance

- Binary: `gem5.opt` (`Garnet_standalone`, pinned gem5 `f5c5a6e`), rebuilt with the new SimObject changes. SHA-256 `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50`.
- Module branches and commits:
  - `feat/ext-qos-contracts` at `9e0fd75`
  - `feat/ext-system-builder` at `557de51`
  - `feat/ext-eval-harness` at `18ea5be`
  - `feat/ext-adaptive-outstanding` at `e4bb10c`
- Each module was validated independently, then integrated on `feat/modular-framework-extensions`. This document reports the independent module runs. Combined-run results are reported separately.
- `../gem5` was verified clean after the build.

## 1. Baseline parity (old vs rebuilt binary)

`simple-mixed` (`069b0e1cbde2a592`) and `ddr4-mixed` (`9f0f4db17e1834f8`) were rerun with all new parameters at their defaults (`adapt_mode="none"`, `start_offset="0ns"`). Requests, payload bytes, `elapsed_ticks`, `memory_systems`, and mean/max read and write latency match the recorded references bit for bit for DSP, NPU and MCU. The only difference is the new `p50`/`p95`/`p99` keys.

Every existing manifest keeps its `configuration_id`: `mixed-simple`, `mixed-ddr4`, `chiplet-naive-setting` (`5ab6417a61b56d24`), Suite A (15 points), Suite B (96) and Suite C (520). New manifest keys (`qos_contracts`, `system`) are emitted only when present.

## 2. QoS contracts vs Suite B

Setup: DDR4, `chiplet_naive`, 16 GiB/s, `link_delay=5ns`, `req_queue_size=resp_queue_size=4`, GEMM, `num_blocks=32`. Contracts: MCU p95 read latency `<= 350 ns` (hard), DSP p95 `<= 220 ns` (soft), NPU bandwidth `>= 7.5 GB/s` (best effort).

| NPU `max_outstanding` | NPU GB/s | Suite B NPU GB/s | Change |
|---:|---:|---:|---:|
| 8 | 5.96 | 5.97 | -0.2% |
| 32 | 8.31 | 8.32 | -0.1% |
| 128 | 8.82 | 8.73 | +1.0% |

| NPU `max_outstanding` | DSP p95 (ns) | MCU p95 (ns) | Contract outcome |
|---:|---:|---:|---|
| 8 | 124 | 264 | hard and soft pass; best-effort bandwidth target missed (5.96 < 7.5) |
| 32 | 214 | 270 | all pass (DSP margin +6 ns) |
| 128 | 207 | 427 | hard contract fails (margin -77 ns) |

- At `OT=32`, DSP p95 is 214 ns against 195 ns in Suite B (+9.7%). MCU p95 is 270 ns against 307 ns (-12.1%).
- The fail-fast flag `--stop-on-hard-qos` was checked with a deliberately strict 10 ns contract on `SimpleMemory` (observed 33 ns). The grid stopped after the first point.
- Caveat: Suite B used the default 16/16 queues and this study uses 4/4. Suite C shows `q=4` and `q=16` give nearly the same bandwidth at 16 GiB/s, so bandwidth is comparable. Latency is only approximately comparable.

## 3. Adaptive outstanding limits vs fixed limits

Setup: DDR4, `chiplet_naive`, 16 GiB/s, `q=4/4`, large Convolution and large GEMM. Adaptive policies use `min_outstanding=4`, `max_outstanding=64`.

| Policy | Conv GB/s | Conv req stalls | GEMM GB/s | GEMM req stalls |
|---|---:|---:|---:|---:|
| fixed 64 | 6.38 | 7,526 | 9.34 | 28,022 |
| fixed 16 | 5.63 | 1,677 | 7.83 | 3,955 |
| `aimd` | 5.09 | 1,893 | 6.61 | 2,588 |
| `hysteresis` | 5.62 | 2,282 | 7.06 | 2,890 |

Comparison with Suite B (GEMM, DDR4 chiplet): fixed 16 gives 7.83 GB/s against 7.68 (+2.0%), and fixed 64 gives 9.34 against 8.73 (+6.9%).

- Against fixed 64, adaptive cuts request stalls by 74.8% (`aimd`, Conv), 69.7% (`hysteresis`, Conv), 90.8% (`aimd`, GEMM) and 89.7% (`hysteresis`, GEMM). It costs 11.9% to 29.2% of NPU bandwidth.
- Against fixed 16, which is the fair comparison, adaptive does not win:
  - Conv `aimd`: -9.6% bandwidth and +12.9% stalls.
  - GEMM `aimd`: -15.6% bandwidth for -34.6% stalls.
  - GEMM `hysteresis`: -9.8% bandwidth for -26.9% stalls.
- Conclusion: a well-chosen static limit captures most of the benefit. Adaptive control only beats an over-provisioned limit.
- Limitation: DSP and MCU p95 were identical across all four policies (DSP 170/172 ns, MCU 182/161 ns). Those initiators finished while the NPU was still in its initialization phase, so this study does not test the tail-latency claim. A follow-up needs DSP/MCU `start_offset` so their bursts land inside the NPU work phase.
- Other checks passed: `start_offset=500ns` shifted the MCU window as expected, and all four feedback signals (`retry_rate`, `latency_ratio`, `link_occupancy`, `peer_latency`) ran without errors. `peer_latency` produced zero throttle events in that run for the same overlap reason.

## 4. Fairness and interference metrics vs Suite B

Setup: 12 points, `OT` in {4, 16, 32, 64} and DSP `idle_gap` in {250 ns, 1 us, 4 us}, DDR4 `chiplet_naive`, `q=4/4`.

At `idle_gap=250ns`:

| NPU `OT` | NPU bandwidth share | Jain's bandwidth index | Read latency spread (max/min mean) |
|---:|---:|---:|---:|
| 4 | 0.832 | 0.464 | 1.07 |
| 16 | 0.901 | 0.406 | 2.31 |
| 32 | 0.9185 | 0.3922 | 3.12 |
| 64 | 0.9188 | 0.3920 | 4.27 |

- Bandwidth share plateaus at `OT=32`, matching Suite B's finding that `OT` 64 to 256 adds under 0.1 GB/s.
- Latency spread keeps widening past the knee. MCU p99/p50 rises from 1.80 at `OT=32` to 4.52 at `OT=64`, consistent with Suite B's rising MCU p95.
- Jain's index has a floor of 1/3 for three initiators, so 0.35 to 0.46 is near the floor. It reflects demand asymmetry between the NPU and DSP/MCU, not scheduler unfairness. A demand-normalized variant would be a better fairness signal.
- The 2-seed sweep (`payload_seed` 78 and 99) passed verification in both runs and produced distinct seeds.

## 5. System builder vs analytic model

- 2-hop HBM2 chain (`die_far` to `die_mid` to `mem_die`, 10 ns per link, 16 GiB/s): `dsp_far` mean read latency is 56.3 ns above `mcu_near`.
- Expected from the link model: 4 traversals x 10 ns plus 4 x 3.725 ns wire time (64 B at 16 GiB/s) = 54.9 ns. The measured value is 1.4 ns above that. p50 differs by 73.0 ns and is noisier.
- DSP and MCU also differ in request size and contention, so this comparison is not fully controlled.
- 3-chiplet star on DDR4 with four initiators: 24,192 of 24,192 requests completed and verified, 1,719 request stalls and 1,428 response stalls aggregated over both links, 7.97 GB/s aggregate.
- `config_a` preset run reproduced `configuration_id` `069b0e1cbde2a592`.

## 6. Combined four-module run

Setup (`experiments/cases/combined-modular-framework-study.json`): 3-chiplet star on DDR4 (`compute_npu_die` and `compute_rt_die` connected to `mem_hub_die`, `link_delay=5ns`, `link_bandwidth=16GiB/s`, `req_queue_size=resp_queue_size=4`). `npu_0` runs `gemm` `small` (`max_outstanding=64`, `min_outstanding=4`, `start_offset=0ns`), while `dsp_0` and `mcu_0` use `start_offset=20us` so their bursts overlap the NPU work phase. QoS contracts: `mcu_0` (`class:control`) p95 read latency `<= 450 ns` (hard), `dsp_0` (`class:realtime`) p95 read latency `<= 300 ns` (soft), `npu_0` (`class:bandwidth`) bandwidth `>= 4.0 GB/s` (best effort).

| Metric | `none` (`601d76222bb415c3`) | `aimd` (`54bd404778375bfc`) | Change |
|---|---:|---:|---:|
| Aggregate throughput (GB/s) | 5.4837 | 4.5109 | -17.7% |
| NPU throughput (GB/s) | 8.5195 | 3.7616 | -55.8% |
| MCU p95 read latency (ns) | 270 | 194 | -28.1% |
| DSP p95 read latency (ns) | 80 | 80 | 0.0% |
| `retry_requests_sent` | 2,368 | 542 | -77.1% |
| Jain's bandwidth index | 0.4069 | 0.4942 | +21.5% |
| Read latency spread ratio | 3.328 | 1.2063 | -63.8% |
| p95 read latency spread ratio | 6.3125 | 2.5125 | -60.2% |
| `qos_passed` | true | true (best-effort missed) | — |

In the `aimd` run, the controller logged 69 updates, 10 throttle events, and 6 unthrottle events, reaching a minimum effective limit of 4 and a mean effective limit of 4.74. Both hard and soft QoS contracts passed in both runs, while `aimd` missed the 4.0 GB/s best-effort NPU bandwidth target (3.7616 GB/s).

- This is the first study where DSP and MCU traffic overlaps the NPU work phase, so it is the first measurement of the tail-latency effect: MCU p95 read latency drops 28.1% (270 ns to 194 ns), while DSP p95 stays at 80 ns.
- Because the mean effective limit (4.74) sits near the floor (4), the AIMD controller behaved close to a static cap of 4.
- There is no fixed-OT control (such as `max_outstanding=4` with `adapt_mode="none"`) in this study, so the tail-latency and stall benefit cannot yet be separated from simply capping the NPU at 4.

Integration acceptance checks also passed across the combined tree: `run_acceptance.py` passed, baseline parity matched 149/149 (`mixed-simple`) and 163/163 (`mixed-ddr4`) metrics, and 79/79 unit tests passed.

## 7. Open items

1. Redesign the adaptive study so DSP/MCU traffic overlaps the NPU work phase, then rerun.
2. Add a demand-normalized fairness metric alongside Jain's index.
3. Rerun the QoS study at queue depth 16/16 to remove the queue-depth caveat when comparing with Suite B.
4. Add a fixed-OT control (e.g., `max_outstanding=4` with `adapt_mode="none"`) to the overlapping combined study to separate adaptive controller behavior from a static concurrency cap.
