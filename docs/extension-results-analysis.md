# Extension Results Analysis: New Runs vs Previous Experiments

This document compares the first `gem5.opt` runs of the system builder module against the earlier Suite A, B and C results (`docs/suite-a-analysis.md`, `docs/suite-b-analysis.md`, `docs/suite-c-analysis.md`). All numbers come from real simulations. Nothing here is a model estimate unless stated.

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

## 5. System builder vs analytic model

- 2-hop HBM2 chain (`die_far` to `die_mid` to `mem_die`, 10 ns per link, 16 GiB/s): `dsp_far` mean read latency is 56.3 ns above `mcu_near`.
- Expected from the link model: 4 traversals x 10 ns plus 4 x 3.725 ns wire time (64 B at 16 GiB/s) = 54.9 ns. The measured value is 1.4 ns above that. p50 differs by 73.0 ns and is noisier.
- DSP and MCU also differ in request size and contention, so this comparison is not fully controlled.
- 3-chiplet star on DDR4 with four initiators: 24,192 of 24,192 requests completed and verified, 1,719 request stalls and 1,428 response stalls aggregated over both links, 7.97 GB/s aggregate.
- `config_a` preset run reproduced `configuration_id` `069b0e1cbde2a592`.

## 6. Open items

1. Redesign the adaptive study so DSP/MCU traffic overlaps the NPU work phase, then rerun.
2. Add a demand-normalized fairness metric alongside Jain's index.
3. Rerun the QoS study at queue depth 16/16 to remove the queue-depth caveat when comparing with Suite B.
4. Report combined four-module results after the integration run completes.
