# Extension Results Analysis: New Runs vs Previous Experiments

This document compares the first `gem5.opt` runs of the fairness and interference harness module against the earlier Suite A, B and C results (`docs/suite-a-analysis.md`, `docs/suite-b-analysis.md`, `docs/suite-c-analysis.md`). All numbers come from real simulations. Nothing here is a model estimate unless stated.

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

## 6. Open items

1. Redesign the adaptive study so DSP/MCU traffic overlaps the NPU work phase, then rerun.
2. Add a demand-normalized fairness metric alongside Jain's index.
3. Rerun the QoS study at queue depth 16/16 to remove the queue-depth caveat when comparing with Suite B.
4. Report combined four-module results after the integration run completes.
