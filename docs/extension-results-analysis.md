# Extension Results Analysis: New Runs vs Previous Experiments

This document compares the first `gem5.opt` runs of the adaptive outstanding limits module against the earlier Suite A, B and C results (`docs/suite-a-analysis.md`, `docs/suite-b-analysis.md`, `docs/suite-c-analysis.md`). All numbers come from real simulations. Nothing here is a model estimate unless stated.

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

## 6. Open items

1. Redesign the adaptive study so DSP/MCU traffic overlaps the NPU work phase, then rerun.
2. Add a demand-normalized fairness metric alongside Jain's index.
3. Rerun the QoS study at queue depth 16/16 to remove the queue-depth caveat when comparing with Suite B.
4. Report combined four-module results after the integration run completes.
