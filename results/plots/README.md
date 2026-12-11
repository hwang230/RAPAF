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
