# RAPAF QoS Contracts Plots & Summary

Editable Excalidraw v2 boards, PNG previews, and `sweep.csv` for Module 1 (`qos-contracts/`): `chiplet_naive` (`ddr4`, `gemm`, `num_blocks=32`, `5ns`, `16GiB/s`, `req=4`, `resp=4`) sweeping `initiators.npu.max_outstanding` over `8, 32, 128` against hard (`mcu_control_p95_hard <= 350 ns`), soft (`dsp_realtime_p95_soft <= 220 ns`), and best-effort (`npu_gemm_bandwidth_target >= 7.5 GB/s`) contracts, alongside fail-fast `stop_on_hard_qos` validation.
- **Simulator binary (`gem5.opt`) SHA-256:** `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50` (source revision `9e0fd755f0ed6b7cf02ceb37c3cbf8a813d0967b`).
- **Key measurements:** `OT = 32` passes all three contracts at `8.31 GB/s` NPU bandwidth (`MCU p95 = 270 ns`, `DSP p95 = 214 ns`), `OT = 8` misses the best-effort target (`5.96 GB/s`), and `OT = 128` breaches the MCU hard contract (`427 ns > 350 ns`, margin `-77.00 ns`).
