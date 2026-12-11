# RAPAF Extension Plots & Summaries

## Module 1: QoS Contracts (`qos-contracts/`)

`chiplet_naive` (`ddr4`, `gemm`, `num_blocks=32`, `5ns`, `16GiB/s`, `req=4`, `resp=4`) sweeping `initiators.npu.max_outstanding` over `8, 32, 128` against hard (`mcu_control_p95_hard <= 350 ns`), soft (`dsp_realtime_p95_soft <= 220 ns`), and best-effort (`npu_gemm_bandwidth_target >= 7.5 GB/s`) contracts, alongside fail-fast `stop_on_hard_qos` validation.
- **Simulator binary (`gem5.opt`) SHA-256:** `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50` (source revision `9e0fd755f0ed6b7cf02ceb37c3cbf8a813d0967b`).
- **Key measurements:** `OT = 32` passes all three contracts at `8.31 GB/s` NPU bandwidth (`MCU p95 = 270 ns`, `DSP p95 = 214 ns`), `OT = 8` misses the best-effort target (`5.96 GB/s`), and `OT = 128` breaches the MCU hard contract (`427 ns > 350 ns`, margin `-77.00 ns`).

## Module 2: System Builder (`system-builder/`)

3/3 real `gem5.opt` runs (binary SHA-256 `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50`):
- **3-chiplet star (DDR4)**: `npu_0`, `npu_1`, `dsp_0`, `mcu_0` — **24,192 / 24,192** requests verified (`7.97 GB/s` aggregate, `48,384` link packets).
- **2-hop HBM2 chain**: `mcu_near` (0 hops, `76.1 ns` mean), `npu_mid` (1 hop, `127.4 ns`), `dsp_far` (2 hops, `132.4 ns`, **+56.3 ns** over `mcu_near`, `800 / 800` verified).
- **`config_a` preset parity (`xbar` + `simple`)**: `200 / 200` requests verified (`2.44 GB/s` aggregate); initiator and link tables recorded in `sweep.csv` and `link-metrics.csv`.

## Module 3: Evaluation Harness (`eval-harness/`)

12/12 grid + 2/2 seed runs passed: `chiplet_naive` DDR4 (`synthetic`, `num_blocks=8`, `link_delay=5ns`, `16GiB/s`, `q=4/4`) sweeping NPU `max_outstanding` (`4, 16, 32, 64`) × DSP `idle_gap` (`250ns, 1us, 4us`) from `/tmp/rapaf-val-harness-grid`, plus 2-seed payload sweep (`npu.payload_seed` in `{78, 99}`) from `/tmp/rapaf-val-harness-seeds`.
- **Simulator provenance**: `gem5.opt` (`Garnet_standalone`) SHA-256 `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50`.
- **Key trends (`idle_gap=250ns`)**: Jain's bandwidth fairness index falls `0.46 -> 0.39` and NPU bandwidth share rises `0.83 -> 0.92` by `OT=32` then plateaus; mean read latency spread ratio widens monotonically `1.07 -> 4.27` by `OT=64` (p95 spread `1.45 -> 7.24`).

## Module 4: Adaptive Outstanding (`adaptive-outstanding/`)

Generated via `src/experiments/excalidraw_graphs.py spec` from real `gem5.opt` (sha256 `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50`) runs in `/tmp/rapaf-val-adaptive-grid`, `/tmp/rapaf-val-adaptive-signals`, `/tmp/rapaf-val-adaptive-simple`, and `/tmp/rapaf-val-adaptive-ddr4`.
Includes NPU throughput, chiplet link request-queue stalls, AIMD/Hysteresis controller activity, feedback-signal comparisons (`sweep.csv`, `signals.csv`), and bit-for-bit reference parity (`parity.csv`).
Caveat: DSP and MCU `p95_read` latencies were identical across all grid policies because both latency-sensitive initiators finished while the NPU was still in its initialization phase; therefore, adaptive tail-latency benefit is NOT shown by this study—only NPU throughput and link-stall effects are demonstrated.

## Combined Four-Module Study (`combined/`)

2/2 real `gem5.opt` runs from `experiments/cases/combined-modular-framework-study.json` (3-chiplet star on DDR4, `npu_0` `gemm` `small`, `dsp_0` and `mcu_0` with `start_offset=20us`, sweeping `npu_0` `adapt_mode` over `none` vs `aimd`).
- **Key measurements:** `aimd` cuts `mcu_0` p95 read latency by 28.1% (`270 ns -> 194 ns`), reduces `retry_requests_sent` by 77.1% (`2368 -> 542`), and improves Jain's bandwidth index (`0.4069 -> 0.4942`) and read latency spread (`3.328 -> 1.2063`), while reducing `npu_0` throughput by 55.8% (`8.52 -> 3.76 GB/s`, missing the 4.0 GB/s best-effort target; mean effective OT `4.74`).
- **Files:** `combined-none-vs-aimd.{excalidraw,png}`, `combined-fairness-and-stalls.{excalidraw,png}`, and `sweep.csv`.
