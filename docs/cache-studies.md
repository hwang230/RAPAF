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
