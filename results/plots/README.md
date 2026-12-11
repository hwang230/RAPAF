# RAPAF Simulation Plots & Summaries

- **`system-builder/`** (3/3 real `gem5.opt` runs, binary SHA-256 `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50`):
  - **3-chiplet star (DDR4)**: `npu_0`, `npu_1`, `dsp_0`, `mcu_0` — **24,192 / 24,192** requests verified (`7.97 GB/s` aggregate, `48,384` link packets).
  - **2-hop HBM2 chain**: `mcu_near` (0 hops, `76.1 ns` mean), `npu_mid` (1 hop, `127.4 ns`), `dsp_far` (2 hops, `132.4 ns`, **+56.3 ns** over `mcu_near`, `800 / 800` verified).
  - **`config_a` preset parity (`xbar` + `simple`)**: `200 / 200` requests verified (`2.44 GB/s` aggregate); initiator and link tables recorded in `sweep.csv` and `link-metrics.csv`.
