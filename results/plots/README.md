# RAPAF Evaluation Harness Plots

- **`eval-harness/`** (12/12 grid + 2/2 seed runs passed): `chiplet_naive` DDR4 (`synthetic`, `num_blocks=8`, `link_delay=5ns`, `16GiB/s`, `q=4/4`) sweeping NPU `max_outstanding` (`4, 16, 32, 64`) × DSP `idle_gap` (`250ns, 1us, 4us`) from `/tmp/rapaf-val-harness-grid`, plus 2-seed payload sweep (`npu.payload_seed` in `{78, 99}`) from `/tmp/rapaf-val-harness-seeds`.
- **Simulator provenance**: `gem5.opt` (`Garnet_standalone`) SHA-256 `477efadc96062b3a4617565fdd9c3f4e70648182a9118e7156ce432117b4fe50`.
- **Key trends (`idle_gap=250ns`)**: Jain's bandwidth fairness index falls `0.46 -> 0.39` and NPU bandwidth share rises `0.83 -> 0.92` by `OT=32` then plateaus; mean read latency spread ratio widens monotonically `1.07 -> 4.27` by `OT=64` (p95 spread `1.45 -> 7.24`).
