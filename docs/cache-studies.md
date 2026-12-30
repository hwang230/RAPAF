# Cache Hierarchy Studies & Pareto Frontier Analysis (`caches.py`)

This document records empirical `gem5.opt` cache studies for RAPAF's customizable cache hierarchy builder (`src/experiments/heterogeneous_architecture/caches.py`) on Configuration A (`DSP + NPU + MCU`, `chiplet_naive` at `16 GiB/s`, `link_delay = 5 ns`, `req_queue_size = resp_queue_size = 16`, single-channel `DDR4-2400`).

All experiments can be reproduced directly with:

```sh
python3 tools/run_cache_study.py --gem5 ../gem5/build/Garnet_standalone/gem5.opt
```

---

## 1. Study 1 — Cache Architecture Comparison (Cached vs. Uncached)

Five cache architectures were evaluated under identical workloads, interconnect settings, and `DDR4` timing (`mem_size = 64 MiB`):

| Architecture | Total On-Die SRAM | Configuration Summary |
| --- | ---: | --- |
| `no_cache` | `0 KiB` | Uncached baseline (`DSP`, `NPU`, `MCU` -> `die0_xbar`) |
| `l1_wa_lru` | `64 KiB` | NPU private `64 KiB` unified L1 (`write_allocate`, `LRU`); DSP & MCU uncached |
| `l1_nwa_lru` | `64 KiB` | NPU private `64 KiB` unified L1 (`no_write_allocate` via `WriteAllocator`, `LRU`); DSP & MCU uncached |
| `l1_l2_excl` | `608 KiB` | NPU `64 KiB` NWA L1 + `512 KiB` exclusive `BRRIP` L2 (`writeback_clean=True`); DSP `32 KiB` `FIFO` L1; MCU uncached |
| `shared_llc` | `1,120 KiB` | NPU `64 KiB` NWA L1 + DSP `32 KiB` `FIFO` L1 -> shared `1 MiB` inclusive `TreePLRU` LLC; MCU uncached |

### 1A. `Qwen2.5-0.5B SLM` (`prefill_decode`, `int4`, `32 MiB` weight window)

| Cache Arch | SRAM (KiB) | NPU BW (GB/s) | vs. `no_cache` | NPU rd mean / `p99` (ns) | DSP `p95` (ns) | Miss Rates |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `no_cache` | `0` | `6.75` | `0.0%` | `112.7 / 461` | `130` | none |
| `l1_wa_lru` | `64` | `6.74` | `-0.2%` | `114.3 / 461` | `118` | `npu_l1 99.6%` |
| `l1_nwa_lru` | `64` | `6.72` | `-0.5%` | `113.7 / 461` | `157` | `npu_l1 100.0%` |
| `l1_l2_excl` | `608` | `6.74` | `-0.1%` | `113.5 / 461` | **`2`** | `dsp_l1 50.0%`, `npu_l2 99.4%` |
| `shared_llc` | `1,120` | `6.68` | `-1.1%` | `115.2 / 461` | **`2`** | `dsp_l1 50.0%`, `llc 99.7%` |

### 1B. `GEMM (small)` (`~524 KiB` working set)

| Cache Arch | SRAM (KiB) | NPU BW (GB/s) | vs. `no_cache` | NPU rd mean / `p99` (ns) | DSP `p95` (ns) | Miss Rates |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `no_cache` | `0` | `7.71` | `0.0%` | `115.3 / 461` | `161` | none |
| `l1_wa_lru` | `64` | `7.70` | `-0.1%` | `121.9 / 465` | `174` | `npu_l1 99.6%` |
| `l1_nwa_lru` | `64` | `7.79` | `+1.0%` | `122.0 / 465` | `179` | `npu_l1 99.6%` |
| `l1_l2_excl` | `608` | **`14.99`** | **`+94.4%`** | **`56.2 / 64`** | **`2`** | `npu_l1 99.7%`, **`npu_l2 0.6%`** |
| `shared_llc` | `1,120` | **`19.49`** | **`+152.9%`** | **`41.4 / 48`** | **`2`** | `npu_l1 99.9%`, `dsp_l1 50.0%` |

### 1C. `Synthetic` (`16 KiB` working set — `write_allocate` vs. `no_write_allocate`)

| Cache Arch | SRAM (KiB) | NPU BW (GB/s) | vs. `no_cache` | NPU rd mean / `p99` (ns) | DSP `p95` (ns) | Miss Rates |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `no_cache` | `0` | `9.73` | `0.0%` | `121.7 / 224` | `80` | none |
| `l1_wa_lru` | `64` | **`31.91`** | **`+227.8%`** | **`2.0 / 2`** | `80` | `npu_l1 50.0%` |
| `l1_nwa_lru` | `64` | `9.44` | `-3.0%` | `135.4 / 218` | `80` | `npu_l1 99.8%` |
| `l1_l2_excl` | `608` | `18.50` | `+90.1%` | `45.1 / 48` | **`2`** | `npu_l1 100.0%` (L2 hits) |
| `shared_llc` | `1,120` | `25.01` | `+157.0%` | `9.0 / 9` | **`2`** | `npu_l1 100.0%` (LLC hits) |

### Key Architectural Takeaways
- **DSP QoS Isolation:** A `32 KiB` private L1 on DSP cuts background `DSP p95` read latency from **`130–161 ns` down to `2 ns` (`65×–80×` reduction)** across all three workloads by keeping DSP requests off the shared `ChipletLink` and `DDR4` banks.
- **Noisy-Neighbor Protection:** On `Qwen2.5-0.5B`, NPU's `32 MiB` weight stream thrashes the `1 MiB` `shared_llc` (`99.7%` miss), yet DSP stays at `2 ns` because of its private `32 KiB` L1.
- **Allocate Policy Verification:** On `Synthetic`, `l1_wa_lru` allocates on write misses during `Initialize` (`31.91 GB/s`, `2.0 ns` hits), whereas `l1_nwa_lru` bypasses L1 via gem5's `WriteAllocator` (`99.8%` miss, `9.44 GB/s`).

---

## 2. Study 2 — Warm Start vs. Cold Start (`GEMM small`, `engine=schedule`, `mem_size = 4 MiB`)

Because legacy `Phase::Initialize` writes every input line through the initiator port before `ReadBurst`, `write_allocate` caches start **warm** under `verify_mode="final"` and **cold** under `verify_mode="none"`.

| Start Mode | `no_cache` | `L1 64 KiB` | `L2 512 KiB` | `L2 2 MiB` | `L2` Miss Rate (`512K` / `2M`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **COLD** (`verify=none`, `0` init) | `7.63 GB/s` | `7.98` (`+4.6%`) | `8.90` (`+16.7%`) | `8.90` (`+16.7%`) | `81.7% / 81.7%` |
| **SAMPLED** (`verify=sampled`, `192` init) | `7.38 GB/s` | `7.79` (`+5.6%`) | `8.72` (`+18.2%`) | `8.72` (`+18.2%`) | `80.7% / 80.7%` |
| **WARM** (`verify=final`, `13,888` init) | `7.15 GB/s` | `7.13` (`-0.4%`) | `8.51` (`+18.9%`) | **`14.71` (`+105.5%`)** | `51.9% / ~0%` |

- **Methodology rule:** Use `verify_mode="none"` or `"sampled"` for cold-start DRAM/chiplet interconnect studies (`sampled` tracks cold start within `~1.5%` while verifying end-to-end transport integrity). Use `"final"` (or multi-stage `pipeline` workloads) only when explicitly modeling warm producer-consumer LLC residency.

---

## 3. Study 3 — Qwen2.5-0.5B Cold-Start Cache Size Sweep & Full-Scale Sizing

Measured on `Qwen2.5-0.5B` (`prefill_decode`, `int4`, 1 layer, 8 decode tokens, `scale_factor=0.1` -> `~750 KiB` repeating active weight footprint, `verify_mode="none"`, `mem_size = 3 MiB`):

| Cache Config | Total BW (GB/s) | vs. `no_cache` | Prefill / Decode BW (GB/s) | Decode rd mean / `p99` (ns) | `L2` Miss Rate |
| --- | ---: | ---: | ---: | ---: | --- |
| `no_cache` | `7.36` | `0.0%` | `5.25 / 8.73` | `112.7 / 461` | none |
| `L1 64 KiB` | `7.35` | `-0.2%` | `5.28 / 8.68` | `113.6 / 461` | `L1 100.0%` |
| `L2 256 KiB` | `7.29` | `-1.0%` | `5.26 / 8.58` | `114.9 / 461` | `100.0%` |
| `L2 512 KiB` | `7.30` | `-0.8%` | `5.26 / 8.61` | `114.6 / 461` | `100.0%` |
| **`L2 1 MiB` (knee)** | **`10.65`** | **`+44.7%`** | `6.07 / 15.12` | **`63.2 / 183`** | **`31.6%`** |
| **`L2 2 MiB` (full fit)** | **`12.11`** | **`+64.4%`** | `6.20 / 19.33` | **`48.4 / 64`** | **`15.4%`** |

### Scaling the Capacity Cliff to Unscaled Qwen Models (`scale_factor = 1.0`)

| Target Working Set | `Qwen2.5-0.5B` (24L, GQA 14Q/2KV) | `Qwen3-0.6B` (28L, GQA 16Q/8KV) | Recommended Cache Size |
| --- | --- | --- | --- |
| Decode activations + DSP/MCU QoS | `~10 KiB` act + `<32 KiB` DSP | `~6 KiB` act + `<32 KiB` DSP | **Private L1: `32–64 KiB`** |
| Active FP16 KV-cache (`128..2048` tok) | `1.5–24 MiB` (24L) | `14–224 MiB` (28L, `4×` KV) | **L2 / LLC: `8–32 MiB`** (`Qwen2.5`), **`16–64 MiB+`** (`Qwen3`) |
| Single Transformer Layer Weights | `7.5 MiB` (INT4) / `30 MiB` (FP16) | `4.7 MiB` (INT4) / `19 MiB` (FP16) | **L2 / LLC: `8–16 MiB`** (INT4) / `32 MiB` (FP16) |
| Full Model Weights (batch=1 decode) | `~247 MiB` (INT4) / `~988 MiB` (FP16) | `~300 MiB` (INT4) / `~1.2 GiB` (FP16) | **Exceeds single LLC** — requires **HBM2** or multi-chiplet weight sharding |

---

## 4. Pareto-Optimal Point Analysis

Evaluating all tested configurations across three competing objectives—**maximize NPU throughput (`GB/s`)**, **minimize background DSP tail latency (`p95 ns`)**, and **minimize on-die SRAM area (`KiB`)**:

| Pareto Operating Point | SRAM Area | Best Use Case | Why It Is Pareto-Optimal |
| --- | ---: | --- | --- |
| **1. Balanced Sweet Spot (Recommended Overall): `l1_l2_excl`** *(NPU `64K` NWA L1 + `512K` Excl BRRIP L2 + DSP `32K` FIFO L1)* | **`608 KiB`** | Mixed AI-kernel + real-time DSP/MCU SoCs with strict SRAM area budgets | Achieves **`2 ns` DSP `p95`** (`80×` reduction) and **`+94.4%` GEMM NPU BW** (`14.99 GB/s`, `p99 = 64 ns`) at **`46%` less SRAM** than `shared_llc`, with zero cross-initiator cache pollution between NPU and DSP. Delivers the highest throughput gain per KiB of SRAM (`+0.155% / KiB`). |
| **2. Max-Throughput Frontier: `shared_llc`** *(NPU `64K` NWA L1 + DSP `32K` FIFO L1 + `1 MiB` Shared Incl TreePLRU LLC)* | **`1,120 KiB`** | Performance-first heterogeneous SoCs where `~1 MiB+` on-die LLC is affordable | Strictly highest throughput and lowest tail latency on cacheable AI kernels (**`19.49 GB/s`, `+152.9%` on GEMM**, `p99 = 48 ns`; **`25.01 GB/s`, `+157.0%` on Synthetic**) while retaining **`2 ns` DSP `p95`** via private `dsp_l1`. |
| **3. Qwen SLM Capacity Knee: `L2 >= 1× active weight/KV window`** *(`1–2 MiB` in `0.1×` sweep; **`8–32 MiB`** LLC at `1.0×` `Qwen2.5-0.5B` INT4)* | **`1–2 MiB`** *(scaled)* / **`8–32 MiB`** *(full)* | Autoregressive Qwen SLM prefill + decode | Any cache below the repeating weight/KV working set (`64K–512K` in the sweep) is **strictly dominated by `no_cache`** (`100%` miss, `-0.2%` to `-1.0%` slowdown). Crossing the knee (`L2 1M -> 2M`) jumps decode BW by **`+73%` to `+121%`** and cuts decode `p99` from `461 ns` to `64 ns`. |
| **4. Strictly Dominated (Avoid):** `l1_wa_lru` / `l1_nwa_lru` (`64 KiB` NPU L1 alone) and sub-knee L2 (`256K`/`512K` on Qwen) | `64–512 KiB` | None (except tiny `<64 KiB` synthetic buffers) | `99.6%–100%` miss rates add tag-lookup latency (`-0.1%` to `-1.0%` NPU BW) without isolating DSP (`DSP p95` remains `118–179 ns`). |

**Bottom-line recommendation:**
- **Most Pareto-efficient general point (best BW + QoS per KiB SRAM):** **`l1_l2_excl` (`608 KiB`)** for area-constrained systems, upgrading to **`shared_llc` (`1,120 KiB`, private L1s + inclusive TreePLRU LLC)** when maximizing AI-kernel throughput is prioritized.
- **For full-scale `Qwen2.5-0.5B` (INT4) on Config A:** Pair a **`32 KiB` private DSP L1** (mandatory for `2 ns` DSP QoS) with either **`no_cache` on NPU + HBM2** (for batch=1 24-layer streaming decode) or an **`8–32 MiB` shared LLC** (to keep full 24-layer KV-cache + single-layer INT4 weights resident).

---

## 5. Study 4 — Dropping Private `npu_l2` & Realistic Address Reuse (`reuse_mode`: `stream` vs. `reuse`)

To test whether a `512 KiB` private NPU L2 is worthwhile under realistic latencies (`L1 = 2 cyc`, `L2 = 8 cyc`, `4 MiB Shared SLC = 12 cyc`), and to isolate pure streaming (`reuse_mode="stream"`) from realistic tile/token address reuse (`reuse_mode="reuse"`, resetting weight/KV-read cursors per tile or decode pass via `SlmInitiator` TSV column 17 `reset_flags`), 64 cold-start runs (`verify_mode="none"`, `mem_size = 16 MiB`, `chiplet_naive 16 GiB/s, 5 ns`) were executed across `DDR4` and `HBM2`:

- **`no_cache` (`0 KiB`)**: Uncached baseline.
- **`dsp_mcu_only` (`48 KiB`)**: DSP `32 KiB` L1 + MCU `16 KiB` L1; NPU uncached/bypass.
- **`no_npu_l2_slc` (`4,208 KiB`)**: NPU `64 KiB` NWA L1 + DSP `32 KiB` L1 + MCU `16 KiB` L1 -> `4 MiB` Shared SLC directly (**no private `npu_l2`**).
- **`with_npu_l2_slc` (`4,720 KiB`)**: Same as above plus `512 KiB` exclusive `BRRIP` `npu_l2`.

### 5A. Realistic Address Reuse (`reuse_mode="reuse"`, COLD start)

| Memory & Workload | `no_cache` NPU BW | `dsp_mcu_only` (`48K`) | **`no_npu_l2_slc` (`4.1M`)** | `with_npu_l2_slc` (`4.6M`) | Link Traffic Offload |
| --- | ---: | ---: | ---: | ---: | ---: |
| **DDR4 · `qwen2.5_0.5b`** | `6.76 GB/s` (`Dec 8.78`) | `6.76` (`+0.0%`, DSP `2ns`) | **`9.07` (`+34.2%`, `Dec 22.37`)** | `8.39` (`+24.0%`, `Dec 18.10`) | `-52.3%` |
| **DDR4 · `conv_med`** | `5.60 GB/s` | `5.64` (`+0.8%`) | **`6.61` (`+18.0%`)** | `6.28` (`+12.1%`) | `-37.9%` |
| **DDR4 · `gemm_med`** | `7.94 GB/s` | `7.96` (`+0.2%`) | **`20.00` (`+151.8%`)** | `17.34` (`+118.4%`) | `-81.6%` |
| **DDR4 · `attention`** | `6.89 GB/s` | `7.29` (`+5.7%`) | **`21.72` (`+215.2%`)** | `20.66` (`+199.8%`) | `-92.2%` |
| **HBM2 · `qwen2.5_0.5b`** | `6.10 GB/s` (`Dec 7.68`) | `6.10` (`+0.0%`, DSP `2ns`) | **`7.98` (`+30.9%`, `Dec 20.66`)** | `7.28` (`+19.3%`, `Dec 17.44`) | `-52.3%` |
| **HBM2 · `conv_med`** | `5.25 GB/s` | `5.24` (`-0.2%`) | **`5.79` (`+10.2%`)** | `5.40` (`+2.8%`) | `-37.9%` |
| **HBM2 · `gemm_med`** | `7.24 GB/s` | `7.24` (`+0.1%`) | **`17.76` (`+145.5%`)** | `15.16` (`+109.6%`) | `-81.6%` |
| **HBM2 · `attention`** | `6.59 GB/s` | `6.59` (`+0.1%`) | **`20.34` (`+208.8%`)** | `19.23` (`+192.0%`) | `-92.2%` |

### 5B. Pure Linear Streaming (`reuse_mode="stream"`, COLD start)

| Memory & Workload | `no_cache` NPU BW | **`dsp_mcu_only` (`48K`)** | `no_npu_l2_slc` (`4.1M`) | `with_npu_l2_slc` (`4.6M`) |
| --- | ---: | ---: | ---: | ---: |
| **DDR4 · `qwen2.5_0.5b`** | `6.76 GB/s` | **`6.76` (`0.0%`, DSP `2ns`)** | `6.54` (`-3.2%`) | `6.27` (`-7.3%`) |
| **DDR4 · `gemm_med`** | `7.91 GB/s` | `7.91` (`0.0%`) | **`10.19` (`+28.7%`)** | `9.19` (`+16.2%`) |
| **HBM2 · `qwen2.5_0.5b`** | `6.10 GB/s` | **`6.10` (`0.0%`, DSP `2ns`)** | `5.46` (`-10.5%`) | `5.00` (`-18.0%`) |
| **HBM2 · `conv_med`** | `5.23 GB/s` | **`5.25` (`+0.5%`)** | `4.90` (`-6.2%`) | `4.49` (`-14.1%`) |
| **HBM2 · `attention`** | `6.59 GB/s` | **`6.67` (`+1.1%`)** | `5.93` (`-10.1%`) | `5.38` (`-18.5%`) |

### Updated Pareto Conclusions
1. **Drop private `npu_l2`:** `no_npu_l2_slc` **strictly dominates** `with_npu_l2_slc` across **16/16** `(memory × reuse_mode × workload)` scenarios—delivering `+5%` to `+36%` higher NPU throughput while saving `512 KiB` of SRAM (`npu_l2` suffered `99.5%–100%` miss rates and added dead `8 ns` serial lookup latency).
2. **Two clean Pareto winners depending on workload locality:**
   - **High-locality / reused tensors (`reuse_mode="reuse"`):** **`no_npu_l2_slc`** (`64K` NWA NPU L1 + `32K` DSP L1 + `16K` MCU L1 -> `4 MiB` Shared SLC) wins decisively: **`+155%`–`+169%` Qwen decode BW**, **`+145%`–`+152%` GEMM BW**, **`+209%`–`+215%` Attention BW**, **`+10%`–`+18%` Conv BW**, and `38%–92%` `ChipletLink` traffic offload.
   - **Pure 1-pass streaming (`reuse_mode="stream"` > LLC):** **`dsp_mcu_only`** (`48 KiB` total: DSP `32K` L1 + MCU `16K` L1, NPU uncached/bypass) wins—zero NPU latency penalty (`0.0%` vs `-10.5%` to `-18.5%` on HBM2) while preserving `2 ns` DSP QoS.

---

## 6. Real-World Silicon Sizing & Small-Workload Optimization Guide

### Typical Silicon Cache Sizes by Component
To keep RAPAF architectural models realistic against commercial hardware:

| Component | Typical Private L1 | Typical Private L2 / TCM | Shared On-Die SLC / LLC |
| --- | --- | --- | --- |
| **MCU** (Cortex-M / small RISC-V) | `0–32 KiB` | None (or `64–256 KiB` TCM) | Usually bypasses or shares SoC SLC |
| **DSP** (Hexagon / Tensilica) | `32–64 KiB` | `256 KiB – 1 MiB` (VTCM up to `2–4 MiB`) | Shares SoC SLC |
| **CPU Core** (Embedded vs. Server) | `32–64 KiB` split `L1I`+`L1D` | `128–512 KiB` (edge) / `1–2 MiB` (server) | `4–32 MiB` (mobile/edge) / `32–256 MiB` (server) |
| **NPU / AI Accelerator** | `32–64 KiB` (or scratchpad) | Often **omitted** as tag-checked L2 (`512 KiB–4 MiB` software SRAM instead) | `4–32 MiB` shared die-level SLC (datacenter GPUs: `50 MiB` shared L2) |

### Best Options for Smaller Workloads (`< 64 KiB` to `~512 KiB`)
For short bursts and small working sets (`Synthetic`, `DSP`/`MCU`, `Attention`, `Conv`/`GEMM small`), round-trip latency and cold compulsory misses dominate over peak memory bandwidth:

1. **Prefer a Flat 1-Level Cache Over Multi-Level Stacks:**
   - **Working set `<= 64 KiB` (`Synthetic`, `DSP`, `MCU`, `Attention` tiles):** Attach a **1-level private L1 only** (`32–64 KiB`, `1–2 cyc`, `LRU`/`FIFO`) with no L2 or SLC. On `Synthetic`, 1-level `l1_wa_lru` achieved **`31.91 GB/s` (`2.0 ns`)**, outperforming deeper stacks (`shared_llc`: `25.01 GB/s`, `9.0 ns`; `l1_l2_excl`: `18.50 GB/s`, `45.1 ns`).
   - **Working set `128–512 KiB` (`GEMM`/`Conv small`):** Use a single `512 KiB–1 MiB` cache (`4–8 cyc`, `TreePLRU`) rather than a 3-level hierarchy that accumulates serial miss latency.
2. **Use `write_allocate` (Not `no_write_allocate`):**
   - `no_write_allocate` is beneficial for large streaming writes that would evict hot weights, but penalizes small workloads with read-after-write or producer-consumer reuse (`Synthetic`: `31.91 GB/s` with `write_allocate` vs. `9.44 GB/s` with `no_write_allocate`).
3. **Latency-First Interconnect, Concurrency, and Memory Selection:**
   - Keep `link_delay` low (`1–2 ns`) or co-locate small latency-sensitive initiators on `memory_chiplet` (`0` hops in `system_builder.py`).
   - Use modest queues (`req_queue_size = resp_queue_size = 4`) and moderate concurrency (`max_outstanding = 4–8`) to protect DSP/MCU tail latency without starving short bursts.
   - For `< 10 us` bursts, on-die SRAM (`SimpleMemory`) or on-die L1/SLC (`2–12 ns`) outperforms DRAM/HBM2 (`50–110 ns` row-open RTT).
4. **Recommended Future Extensions for Small & Cold-Start Workloads:**
   - **Hardware Prefetchers (`caches.py`):** Expose gem5's native `StridePrefetcher` and `TaggedPrefetcher` on `Cache` levels to hide first-pass cold compulsory misses on sequential kernels (`conv_med`/`attention` under `verify_mode="none"`).
   - **Local Scratchpad / TCM (`local_memory` in `system_builder.py`):** Provide deterministic `1–2 ns` private SRAM with zero tag-lookup overhead and zero conflict misses for DSP, MCU, and pinned NPU tile buffers.


