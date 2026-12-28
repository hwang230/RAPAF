# Extension Results Analysis: Python Framework Extensions vs Suites A-C

This document summarizes the first `gem5.opt` validation runs of the three Python-only modular extensions merged onto `main` (**QoS Contracts**, **Modular System Builder**, and **Evaluation Harness**) against earlier Suite A, B, and C results (`docs/suite-a-analysis.md`, `docs/suite-b-analysis.md`, `docs/suite-c-analysis.md`).

> **Scope note:** Module 4 (`feat/ext-adaptive-outstanding`, C++ adaptive outstanding-request limits) is intentionally deferred from this merge so `main` requires **no `gem5.opt` rebuild**.

## 1. Baseline Parity

`simple-mixed` (`069b0e1cbde2a592`) and `ddr4-mixed` (`9f0f4db17e1834f8`) match recorded references bit-for-bit across requests, payload bytes, `elapsed_ticks`, `memory_systems`, and mean/max read and write latency for DSP, NPU, and MCU.

Every existing manifest keeps its `configuration_id`: `mixed-simple`, `mixed-ddr4`, `chiplet-naive-setting` (`5ab6417a61b56d24`), Suite A (15 points), Suite B (96), and Suite C (520). New manifest keys (`qos_contracts`, `system`) are emitted only when explicitly configured.

## 2. QoS Contracts (`qos_contracts.py`) vs Suite B

Setup: DDR4, `chiplet_naive`, 16 GiB/s, `link_delay=5ns`, `req_queue_size=resp_queue_size=4`, GEMM, `num_blocks=32`. Contracts: MCU p95 read latency `<= 350 ns` (hard), DSP p95 `<= 220 ns` (soft), NPU bandwidth `>= 7.5 GB/s` (best effort).

| NPU `max_outstanding` | NPU GB/s | Suite B NPU GB/s | Change |
|---:|---:|---:|---:|
| 8 | 5.96 | 5.97 | -0.2% |
| 32 | 8.31 | 8.32 | -0.1% |
| 128 | 8.82 | 8.73 | +1.0% |

| NPU `max_outstanding` | DSP p95 (ns) | MCU p95 (ns) | Contract outcome |
|---:|---:|---:|---|
| 8 | 124 | 264 | hard and soft pass; best-effort bandwidth target missed (`5.96 < 7.5`) |
| 32 | 214 | 270 | all pass (DSP margin `+6 ns`) |
| 128 | 207 | 427 | hard contract fails (margin `-77 ns`) |

- Fail-fast `--stop-on-hard-qos` was verified with a 10 ns hard contract on `SimpleMemory` (observed 33 ns); the grid stopped after the first point.
- Caveat: Suite B used 16/16 queues while this study used 4/4, so latency is only approximately comparable; bandwidth at 16 GiB/s is comparable per Suite C.

## 3. Evaluation Harness (`fairness.py`) vs Suite B

Setup: 12 points, NPU `max_outstanding` in `{4, 16, 32, 64}` and DSP `idle_gap` in `{250 ns, 1 us, 4 us}`, DDR4 `chiplet_naive`, `q=4/4`.

At `idle_gap=250ns`:

| NPU `OT` | NPU bandwidth share | Jain's bandwidth index | Read latency spread (max/min mean) |
|---:|---:|---:|---:|
| 4 | 0.832 | 0.464 | 1.07 |
| 16 | 0.901 | 0.406 | 2.31 |
| 32 | 0.9185 | 0.3922 | 3.12 |
| 64 | 0.9188 | 0.3920 | 4.27 |

- Bandwidth share plateaus at `OT=32`, matching Suite B's saturation knee, while latency spread keeps widening past the knee (`MCU p99/p50` rises `1.80 -> 4.52`).
- Jain's index sits near its `1/3` floor for 3 initiators due to demand asymmetry between NPU and DSP/MCU; a demand-normalized fairness metric is a planned follow-up.
- The 2-seed sweep (`payload_seed` 78 and 99) passed native data verification in both runs with distinct seeds.

## 4. Modular System Builder (`system_builder.py`) vs Analytic Model

- **2-hop HBM2 chain** (`die_far -> die_mid -> mem_die`, 10 ns per link, 16 GiB/s): `dsp_far` mean read latency is `56.3 ns` above `mcu_near`, within `1.4 ns` of the `54.9 ns` analytic link model (`4 * 10 ns + 4 * 3.725 ns` wire time for 64 B at 16 GiB/s).
- **3-chiplet star (DDR4, 4 initiators):** `24,192 / 24,192` requests completed and verified (`7.97 GB/s` aggregate, `1,719` req stalls and `1,428` resp stalls aggregated across both links).
- **`config_a` preset parity (`xbar` + `simple`):** Reproduced `configuration_id` `069b0e1cbde2a592` (`200 / 200` requests verified, `2.44 GB/s`).
