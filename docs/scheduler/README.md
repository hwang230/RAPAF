# RAPAF Unified Modular Scheduler Guide

This guide explains how RAPAF's unified scheduler (`scheduler.py` + `SlmInitiator`) works across all supported workloads, hardware configurations, interconnects, and memory targets, as well as how planned hardware extensions plug into the same architecture.

---

## 1. Architecture Overview

RAPAF decouples **what traffic is generated** (workloads) from **how hardware executes and routes it** (configurations, interconnects, and memory targets). The unified scheduler standardizes workload execution into a single canonical operator-sequence format (`schedule_v1`) executed by the C++ `SlmInitiator` gem5 `ClockedObject`:

```text
Workload Spec (JSON / CLI / HF config.json)
        │
        ▼
scheduler.py :: resolve_schedule()        [Pluggable SCHEDULE_BUILDERS registry]
        │
        ▼
Canonical schedule_v1 (JSON) -> 16-column TSV (<initiator>_ops.tsv)
        │
        ▼
SlmInitiator (C++ gem5 ClockedObject)     [4 aligned physical windows + RequestPort]
        │
        ▼
Interconnect (xbar | chiplet_naive | chiplet_custom)
        │
        ▼
Memory Target + CommMonitor (simple | ddr3 | ddr4 | ddr5 | hbm2)
        │
        ▼
<initiator>_summary.json (aggregate + phases_breakdown + op_breakdown) + memory_metrics.json
```

### Execution State Machine (`SlmInitiator`)
For each operator `op_k` in the schedule TSV, `SlmInitiator` runs:

```text
Initialize (bounded) ->
  [OpReadBurst (weights + act + kv) -> OpWaitReads -> OpCompute (compute_delay_ns)
   -> OpWriteBurst (output + kv_append) -> OpWaitWrites -> OpIdle (idle_gap_ns)] × N ops
-> Verify (bounded) -> Done
```

- **4 Physical Memory Windows:** Every scheduled initiator is assigned four non-overlapping, cache-line-aligned, 64B-HBM2-stripe-safe windows (`weight`, `act`, `kv`, `output`). Logical addresses wrap inside each window via modulo addressing so large models (e.g., Qwen weights) fit cleanly inside `mem_size` without overlapping other initiators.
- **Verification Modes (`verify_mode`):**
  - `sampled` *(default)*: Initializes a fixed 64-request sentinel in each read window (`64 × 3 = 192` init writes) and verifies up to 64 output lines at the end. Proves end-to-end transport integrity while avoiding multi-second full-weight initialization overhead (`~1.9x` faster grid searches than legacy full-init).
  - `none`: Skips `Initialize` and `Verify` completely (fastest pure-timing mode).
  - `final`: Full initialization and verification of every slot in the physical windows.
- **Address Reuse Modes (`reuse_mode`, TSV column 17 `reset_flags`):**
  - `stream` *(default)*: Monotonic cursor advancement across windows (backward-compatible linear streaming).
  - `reuse`: Resets weight & KV-read cursors per tile (`convolution`, `gemm`, `attention`, `rnn`) or per prefill/decode pass (`ai_inference`) so caches observe realistic temporal locality.
- **Telemetry:** Emits the same top-level schema as `SyntheticInitiatorBase` (`requests`, `payload`, `latency_ticks` with `mean`/`max`/`p50`/`p95`/`p99`, `measurement`, `verification_passed`) plus `phases_breakdown` (e.g., `prefill` vs. `decode`) and `op_breakdown` (e.g., `qkv_proj`, `gqa_attn`, `o_proj`, `swiglu_mlp`, `lm_head`).

---

## 2. Supported Workloads

All workload types compile into the same `schedule_v1` format through `src/experiments/heterogeneous_architecture/scheduler.py`:

| Workload Type | Description | Key Manifest Fields |
| --- | --- | --- |
| `synthetic` | Role-specific block/stream/control traffic (`dsp_block`, `npu_stream`, `mcu_control`). `npu_stream` fuses into one continuous burst; `dsp`/`mcu` preserve per-block `compute_delay` and `idle_gap_ns`. | `{"type": "synthetic"}` |
| `ai_kernel` | Single-operator analytical kernels (`convolution`, `gemm`, `attention`, `rnn`) with `small`/`medium`/`large` presets. Maps `aux -> weight_reads`, `input -> activation_reads`, `state -> kv_reads`, `writes -> output_writes`. | `{"type": "ai_kernel", "kernel": "convolution", "size": "large"}` |
| `ai_inference` | Representative Small Language Model (SLM) inference for Hugging Face **Qwen** models (`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen3-0.6B`, or any dense Transformer HF `config.json`). Models GQA head asymmetry, SwiGLU 3-GEMM MLP, tiled prefill + KV-cache writes, and memory-bandwidth-bound autoregressive decode with linearly growing KV-cache reads. | `{"type": "ai_inference", "model": "qwen2.5-0.5b", "phase": "prefill_decode", "precision": "int4", "prompt_len": 128, "decode_tokens": 8, "num_layers": 2, "scale_factor": 0.1}` |
| `pipeline` | Composes an ordered list of heterogeneous stages (`synthetic`, `ai_kernel`, `ai_inference`, `custom_op`) with optional inter-stage `stage_gap` into one continuous op sequence. | `{"type": "pipeline", "stages": [{"type": "ai_kernel", "kernel": "convolution", "num_blocks": 2, "stage_gap": "50ns"}, {"type": "ai_kernel", "kernel": "gemm", "num_blocks": 2}]}` |
| `custom_op` | Direct user-authored list of raw operator dictionaries (`weight_reads`, `activation_reads`, `kv_reads`, `output_writes`, `kv_writes`, `compute_delay_ns`, `idle_gap_ns`, `max_outstanding`). | `{"type": "custom_op", "ops": [...]}` |

### Offline Hugging Face Extraction (`tools/extract_qwen_workload.py`)
Core RAPAF remains Python stdlib-only and offline-reproducible. To generate a reusable schedule JSON from a Hugging Face model config (or optional live PyTorch forward-hook trace):

```sh
# Stdlib-only config extraction (no model weight download)
python3 tools/extract_qwen_workload.py \
  --model Qwen/Qwen2.5-0.5B --phase prefill_decode \
  --prompt-len 128 --decode-tokens 8 --precision int4 --num-layers 2 \
  --output experiments/workloads/qwen2.5-0.5b-prefill128-decode8-int4-2l.json

# Or pass any dense Transformer Hugging Face config.json
python3 tools/extract_qwen_workload.py \
  --config-json path/to/config.json --phase decode --decode-tokens 16 \
  --output experiments/workloads/custom-slm.json

# Optional live PyTorch/Hugging Face forward-hook shape verification (requires torch + transformers)
python3 tools/extract_qwen_workload.py \
  --model Qwen/Qwen2.5-0.5B --mode hf_hooks --output experiments/workloads/qwen-hf-hooks.json
```

### Registering Custom Workload Builders
Extend `scheduler.py` without editing core runner logic by registering a builder function:

```python
from scheduler import register_schedule_builder, resolve_schedule

def build_my_workload(spec, *, role="npu", profile=None, num_blocks=20, config_path=None):
    return resolve_schedule({
        "type": "custom_op",
        "ops": [{"phase": "custom", "op_name": "my_op", "activation_reads": 32, "output_writes": 8}],
    })

register_schedule_builder("my_workload", build_my_workload)
```

---

## 3. Hardware Configurations

The scheduler works across both currently implemented hardware configurations and is designed to compose cleanly with RAPAF's planned architectural extensions.

### A. Configuration A (`config_a`: `DSP + NPU + MCU`) — *Implemented*
Controlled via `--engine` (CLI) or `"engine"` (manifest):
- `auto` *(default)*: Runs `ai_inference`, `pipeline`, and `custom_op` on `SlmInitiator` (NPU) alongside legacy `DspInitiator` + `McuInitiator`. Legacy `synthetic` and `ai_kernel` manifests stay on `SyntheticInitiatorBase` so `experiments/references/` regression baselines remain untouched.
- `schedule`: Runs **all three roles** (`dsp`, `npu`, `mcu`) on the unified `SlmInitiator` engine, automatically partitioning `[0x100000, mem_size)` into disjoint 4-window slices per role.
- `legacy`: Forces `SyntheticInitiatorBase` (rejects `ai_inference`/`pipeline`/`custom_op`).

```sh
# All Configuration A roles on the unified scheduler
../gem5/build/Garnet_standalone/gem5.opt --outdir=out/sched-conv \
  src/experiments/heterogeneous_architecture/run_dsp.py \
  --engine=schedule --workload=ai_kernel --kernel=convolution --memory=ddr4

# Qwen2.5-0.5B SLM on NPU with concurrent DSP + MCU
../gem5/build/Garnet_standalone/gem5.opt --outdir=out/qwen-slm-ddr4 \
  src/experiments/heterogeneous_architecture/run_dsp.py \
  --config experiments/cases/qwen-slm-base.json
```

### B. Custom Multi-Chiplet Topologies (`configuration: "custom"`) — *Implemented*
In `src/experiments/heterogeneous_architecture/system_builder.py`, `ScheduleInitiatorAdapter` is registered under `role: "scheduler"`. Any initiator in `system.initiators` can use `"role": "scheduler"` on any chiplet, with any workload (`ai_inference`, `pipeline`, `ai_kernel`, `synthetic`, `custom_op`), and `system_builder.py` automatically allocates non-overlapping, page- and HBM2-stripe-aligned windows (`window_bytes`, `auto_address: true`).

You can also mix legacy adapters (`dsp`, `npu`, `mcu`) and unified `scheduler` adapters in the same multi-chiplet manifest. See `experiments/cases/custom-multichiplet-slm.json` for a 3-chiplet example (`slm_npu` running Qwen2.5-0.5B + `pipe_npu` running `conv -> gemm` on `compute_ai_die`, `dsp_0` + `mcu_0` on `compute_rt_die`, converging on `mem_hub_die`):

```sh
../gem5/build/Garnet_standalone/gem5.opt --outdir=out/custom-3die-slm \
  src/experiments/heterogeneous_architecture/run_dsp.py \
  --config experiments/cases/custom-multichiplet-slm.json
```

### C. Planned Hardware Extensions (How They Connect to the Scheduler)
`system_builder.py` defines a pluggable `ComponentAdapter` contract (`INITIATOR_REGISTRY`) and reserves `PLANNED_COMPONENT_KINDS = ("cpu", "gpu", "shub", "local_memory", "cache")`. These extensions are explicitly rejected until backed by real gem5 simulation mechanics, and will connect as follows without rewriting `scheduler.py` or `SlmInitiator`:

| Planned Configuration / Component | Role in RAPAF | How It Connects to the Unified Scheduler |
| --- | --- | --- |
| **Configuration B (`CPU + GPU + NPU`)** | Heterogeneous compute using real gem5 CPU/GPU models alongside NPU (`ALL` / `RISCV` gem5 builds). | CPU and GPU register as `ComponentAdapter`s (`cpu` exposing `icache_port` + `dcache_port`, `gpu` exposing its memory ports) while the NPU runs `ScheduleInitiatorAdapter` (`SlmInitiator`) on the same chiplet crossbar and `TrafficRunCoordinator`. |
| **Configuration C (`Multiple CPU`)** | Multi-core CPU cluster for studying SHUB arbitration and shared memory contention. | Multiple `cpu` adapter instances attach to chiplet crossbars; optional background `scheduler` initiators can inject calibrated SLM/DMA stress alongside real CPU workloads. |
| **Configuration Selector** | Non-hardware topology selector choosing among Config A, Config B, Config C, or `custom`. | Translates preset names into canonical `system_builder.py` `system` dicts via `preset_to_system_spec()`, keeping workload schedules independent of the chosen preset. |
| **SHUB (System Hub)** | Traffic aggregation and arbitration layer between initiators and interconnects. | Inserts between `ComponentAdapter` `request_ports` (including `SlmInitiator.port`) and the chiplet crossbar/link without changing initiator or schedule formats. |
| **Initiator Local Memory & Caches** | Private scratchpad/SRAM on initiators or L1/L2/LLC cache hierarchy. | Attaches downstream of `SlmInitiator.port` (or models on-chip SRAM hit/miss filtering). Meanwhile, `on_chip_sram_bytes` in `slm_workloads.py` already models analytical tiling reuse. |

---

## 4. Interconnects, Memory Targets, and Sweeps

Because `SlmInitiator` exposes a standard gem5 timing `RequestPort`, it works unchanged across all implemented interconnects and memory targets:

- **Interconnects:** `xbar` (monolithic `NoncoherentXBar`), `chiplet_naive` (`die0_xbar -> ChipletLink -> die1_xbar`, `flow_control="none"`), and `chiplet_custom` (multi-chiplet DAGs in `system_builder.py`). Planned credit-based chiplet (`flow_control="credit"`) and multi-router star/mesh/Garnet adapters will plug into the same port boundary.
- **Memory Targets:** `simple` (`SimpleMemory`), `ddr3`, `ddr4`, `ddr5` (`MemCtrl`), and `hbm2` (`HBMCtrl` dual pseudo-channels). All schedule ops and physical windows are validated for 64B cache-line and 64B HBM2 stripe alignment (`fits_hbm2_stripe`).
- **Sweeps & Grids (`src/experiments/experiments.py`):**
  - Supported SLM sweep parameters: `workload.phase`, `workload.precision`, `workload.decode_tokens`, alongside `memory`, `interconnect.width`, `interconnect.link_delay`, `interconnect.link_bandwidth`, `interconnect.req_queue_size`, `interconnect.resp_queue_size`, and `initiators.<id>.max_outstanding`.
  - Pre-built suites:
    - `experiments/cases/suite-slm-qwen.json` (`27` points: `ddr4`/`ddr5`/`hbm2` × `prefill`/`decode`/`prefill_decode` × `xbar` vs. `chiplet_naive`).
    - `experiments/cases/suite-c-unified-scheduler.json` (`520` points: full Suite C parity benchmark on `--engine=schedule`).

```sh
# Dry-run plan expansion
python3 src/experiments/experiments.py plan-grid --suite experiments/cases/suite-slm-qwen.json

# Execute full Qwen SLM grid
python3 src/experiments/experiments.py run-grid \
  --suite experiments/cases/suite-slm-qwen.json \
  --output-root experiments/runs/slm-qwen
```

---

## 5. Customizable Per-Initiator & Shared Caches (`caches.py`)

Any initiator (`config_a` or `custom` multi-chiplet) can optionally attach private L1/L2 caches and/or connect to a shared cache (`caches.py`, default OFF so uncached baselines remain untouched):

- **Selective connectivity:** Choose exactly which initiators get private caches (`caches.initiators.<id>` or `system.initiators.<id>.cache`) and which subset shares an L2/LLC (`caches.shared.<id>.initiators` or `system.shared_caches.<id>.initiators`), while other initiators (e.g., `mcu`) bypass directly to the interconnect.
- **Cache structures:**
  - `structure: "unified"` — `l1` -> optional `l2` (1-port initiators: `dsp`, `npu`, `mcu`, `scheduler`).
  - `structure: "split"` — `l1i` + `l1d` -> internal crossbar -> optional `l2` (2-port initiators such as future `cpu` `icache_port` + `dcache_port`; rejected with `ValueError` on 1-port initiators).
- **Policies:**
  - `write_policy`: `"write_back"` (native gem5 `NoncoherentCache`/`Cache`; `"write_through"` is explicitly rejected rather than faked).
  - `allocate_policy`: `"write_allocate"` or `"no_write_allocate"` (uses gem5 `WriteAllocator`).
  - `clusivity`: `"mostly_incl"` or `"mostly_excl"` (with automatic or explicit `writeback_clean`).
  - `replacement_policy`: `"lru"`, `"fifo"`, `"random"`, `"tree_plru"`, `"brrip"`, `"lfu"`.
- **Example manifest:** `experiments/cases/qwen-slm-cached.json` (NPU private L1 no-write-allocate + exclusive L2 BRRIP, DSP private L1 FIFO, shared 1 MiB TreePLRU LLC for NPU+DSP, uncached MCU).
- **Empirical studies & Pareto analysis:** See [docs/cache-studies.md](../cache-studies.md) (reproducible via `python3 tools/run_cache_study.py --gem5 ../gem5/build/Garnet_standalone/gem5.opt`) for cached vs. uncached Config A benchmarks, warm-vs-cold start comparisons, Qwen2.5-0.5B/Qwen3-0.6B cache sizing, and Pareto-optimal operating points.
- **Stats:** Native gem5 cache counters (`overall_hits`, `overall_misses`, `overall_miss_rate`, `overall_avg_miss_latency_ticks`, `writebacks`, `replacements`) are automatically collected into `memory_metrics.json["caches"]`.

### Traffic-Class Auto QoS & Auto Caches (`qos_contracts: "auto"`, `caches: "auto"`)
Instead of manually authoring cache specs and QoS contracts for every initiator, users can tag each initiator with a built-in `traffic_class` (`control`, `latency_sensitive`, `bandwidth_starving`, `compute_bound`, `best_effort`, or custom classes registered via `register_traffic_class()`):

- `"qos_contracts": "auto"` auto-generates `class:<name>` contracts (`hard p95 <= 200 ns` for `latency_sensitive`, `hard p95 <= 300 ns` for `control`, `best_effort bandwidth >= 7.0 GB/s` for `bandwidth_starving`, `soft bandwidth >= 4.0 GB/s` for `compute_bound`).
- `"caches": "auto"` (or `"cache": "auto"` per initiator in `system_builder.py`) auto-attaches Pareto-optimal private L1 caches (`32 KiB` FIFO for `latency_sensitive`, `16 KiB` LRU for `control`, uncached streaming bypass for `bandwidth_starving`).
- See `experiments/cases/qwen-slm-auto-qos.json` for a complete Config A example.

---

## 6. Determinism & Legacy Parity Notes

- **100% Deterministic:** Identical runs on `--engine=schedule` produce bit-exact results across every counter (`payload`, `latency_ticks`, `requests`, `elapsed_ticks`).
- **Parity vs. Legacy `SyntheticInitiatorBase`:** On the full 520-point Suite C grid (`suite-c-unified-scheduler.json`), sustained AI kernels match legacy NPU throughput within `0.0%–0.6%` (`Conv(L) HBM2`: `6.57` vs. `6.57 GB/s`; `GEMM(L) HBM2`: `9.93` vs. `9.95 GB/s`) and reproduce the exact `q=2 -> q=4` link stall cliff while running **`1.9×` faster** (`7.15 min` vs. `13.59 min`).
- **Short-burst DDR4 differences:** Under `verify_mode="sampled"`, every initiator executes the same fixed 192-packet `Initialize` phase, so `dsp`, `npu`, and `mcu` enter `ReadBurst` simultaneously and contend for DDR4 rows (unlike legacy mode where lighter initiators finish `Initialize` and run before heavy NPU `Initialize` completes). Use `--engine=auto` or `--engine=legacy` when comparing against historical `experiments/references/` baselines.
