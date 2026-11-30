# RAPAF Simulation Suite Plots & Summaries

Generated plots (editable Excalidraw v2 boards + PNG previews where rendered) and consolidated `sweep.csv` tables from Configuration A (`DSP + NPU + MCU`) simulations:

- **`suite-a/`** (15/15 passed): Monolithic `xbar` memory-target sweep (`simple`, `ddr4`, `hbm2`) across `synthetic`, default and `large` `convolution`, and default and `large` `gemm` (`num_blocks=32`).
- **`suite-b/`** (10/10 passed): Baseline `chiplet_naive` `link_delay` sweep (`2ns`, `5ns`, `15ns`, `30ns`) vs. monolithic `xbar` on `ddr4` and `hbm2` (`synthetic`, `num_blocks=2`).
- **`suite-b-ot/`** (240/240 passed): Extended `chiplet_naive` NPU `max_outstanding` (`1, 4, 8, 16, 32, 64, 128, 256`) × `link_delay` (`2ns`–`30ns`) sweep across `convolution`, `attention`, and `gemm` on `ddr4` and `hbm2` + monolithic `xbar` references, including `suite_b_best_ot.csv`.
- **`suite-c/`** (585/585 passed): `chiplet_naive` grid search over `link_bandwidth` (`4GiB/s`–`32GiB/s`), `req_queue_size` (`2`–`16`), and `resp_queue_size` (`2`–`16`) across `convolution`, `attention`, and `gemm` on `ddr4`, `hbm2`, and `simple`, with exact 2D/4D Pareto-front dashboards.
