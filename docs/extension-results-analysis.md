# Extension Results Analysis: New Runs vs Previous Experiments

This document compares the first `gem5.opt` runs of the QoS contracts module against the earlier Suite A, B and C results (`docs/suite-a-analysis.md`, `docs/suite-b-analysis.md`, `docs/suite-c-analysis.md`). All numbers come from real simulations. Nothing here is a model estimate unless stated.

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

## 6. Open items

1. Redesign the adaptive study so DSP/MCU traffic overlaps the NPU work phase, then rerun.
2. Add a demand-normalized fairness metric alongside Jain's index.
3. Rerun the QoS study at queue depth 16/16 to remove the queue-depth caveat when comparing with Suite B.
4. Report combined four-module results after the integration run completes.
