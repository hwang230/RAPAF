#!/usr/bin/env python3
"""Reproducible Config A cache architecture, warm-vs-cold, and Qwen size-sweep study runner.

Runs all three empirical cache studies documented in ``docs/cache-studies.md``
against a compiled ``gem5.opt`` binary, reports measured throughput/latency/miss
rates, and identifies Pareto-optimal configurations (NPU BW, DSP p95, total SRAM).
"""

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "src" / "experiments" / "heterogeneous_architecture" / "run_dsp.py"
DEFAULT_GEM5 = REPO_ROOT.parent / "gem5" / "build" / "Garnet_standalone" / "gem5.opt"

DEFAULT_INTERCONNECT = {
    "width": 16,
    "frontend_latency": 1,
    "forward_latency": 1,
    "response_latency": 1,
    "link_delay": "5ns",
    "link_bandwidth": "16GiB/s",
    "req_queue_size": 16,
    "resp_queue_size": 16,
    "flow_control": "none",
}

ARCH_SRAM_KIB = {
    "no_cache": 0,
    "l1_wa_lru": 64,
    "l1_nwa_lru": 64,
    "l1_l2_excl": 608,   # NPU 64K L1 + 512K L2 + DSP 32K L1
    "shared_llc": 1120,  # NPU 64K L1 + DSP 32K L1 + Shared 1024K LLC
}


def run_case(gem5, root, name, manifest, extra_cli=()):
    cfg_path = root / f"{name}.json"
    cfg_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    out = root / name
    out.mkdir()
    cmd = [str(gem5), f"--outdir={out}", str(RUNNER), "--config", str(cfg_path), *extra_cli]
    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"{name} failed ({res.returncode}):\n{res.stdout}\n{res.stderr}")
    npu = json.loads((out / "npu_summary.json").read_text(encoding="utf-8"))
    dsp = json.loads((out / "dsp_summary.json").read_text(encoding="utf-8"))
    met = json.loads((out / "memory_metrics.json").read_text(encoding="utf-8"))
    return npu, dsp, met


def pareto_front(points):
    """Return non-dominated points maximizing npu_bw and minimizing dsp_p95 and sram_kib."""
    front = []
    for p in points:
        dominated = False
        for q in points:
            if q is p:
                continue
            no_worse = (
                q["npu_bw"] >= p["npu_bw"]
                and q["dsp_p95"] <= p["dsp_p95"]
                and q["sram_kib"] <= p["sram_kib"]
            )
            strictly_better = (
                q["npu_bw"] > p["npu_bw"]
                or q["dsp_p95"] < p["dsp_p95"]
                or q["sram_kib"] < p["sram_kib"]
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(p)
    return front


def fmt_caches(met):
    parts = []
    for k, v in met.get("caches", {}).items():
        mr = v.get("overall_miss_rate")
        if mr is not None:
            parts.append(f"{k}_miss={mr * 100:.1f}%")
    return " ".join(parts) or "none"


def run_arch_matrix(gem5, root):
    workloads = {
        "qwen_slm": {
            "workload": {
                "type": "ai_inference", "model": "qwen2.5-0.5b", "phase": "prefill_decode",
                "precision": "int4", "prompt_len": 64, "decode_tokens": 4,
                "num_layers": 1, "scale_factor": 0.05, "verify_mode": "sampled",
            },
            "num_blocks": 8,
            "initiators": {"dsp": {}, "npu": {"max_outstanding": 16, "request_spacing": "1ns"}, "mcu": {}},
        },
        "gemm": {
            "workload": {"type": "ai_kernel", "kernel": "gemm", "size": "small"},
            "num_blocks": 8,
            "initiators": {"dsp": {}, "npu": {"max_outstanding": 16}, "mcu": {}},
        },
        "synthetic": {
            "workload": {"type": "synthetic"},
            "num_blocks": 16,
            "initiators": {"dsp": {}, "npu": {"max_outstanding": 16}, "mcu": {}},
        },
    }
    cache_archs = {
        "no_cache": None,
        "l1_wa_lru": {
            "initiators": {
                "npu": {"structure": "unified", "l1": {"size": "64KiB", "assoc": 4, "allocate_policy": "write_allocate", "replacement_policy": "lru", "mshrs": 16}},
            }
        },
        "l1_nwa_lru": {
            "initiators": {
                "npu": {"structure": "unified", "l1": {"size": "64KiB", "assoc": 4, "allocate_policy": "no_write_allocate", "replacement_policy": "lru", "mshrs": 16}},
            }
        },
        "l1_l2_excl": {
            "initiators": {
                "npu": {
                    "structure": "unified",
                    "l1": {"size": "64KiB", "assoc": 4, "allocate_policy": "no_write_allocate", "clusivity": "mostly_incl", "replacement_policy": "lru", "mshrs": 16},
                    "l2": {"size": "512KiB", "assoc": 8, "allocate_policy": "write_allocate", "clusivity": "mostly_excl", "replacement_policy": "brrip", "mshrs": 32},
                },
                "dsp": {"structure": "unified", "l1": {"size": "32KiB", "assoc": 4, "replacement_policy": "fifo"}},
            }
        },
        "shared_llc": {
            "initiators": {
                "npu": {"structure": "unified", "l1": {"size": "64KiB", "assoc": 4, "allocate_policy": "no_write_allocate", "replacement_policy": "lru", "mshrs": 16}},
                "dsp": {"structure": "unified", "l1": {"size": "32KiB", "assoc": 4, "replacement_policy": "fifo"}},
            },
            "shared": {
                "llc": {"initiators": ["npu", "dsp"], "size": "1MiB", "assoc": 16, "clusivity": "mostly_incl", "replacement_policy": "tree_plru", "mshrs": 32},
            },
        },
    }
    common = {
        "architecture": "chiplet_naive", "configuration": "config_a", "connection": "chiplet_naive",
        "memory": "ddr4", "mem_size": "64MiB", "sys_clock": "1GHz", "cache_line_size": 64,
        "timeout": "50ms", "interconnect": DEFAULT_INTERCONNECT,
    }
    results = {}
    for wname, wcfg in workloads.items():
        print(f"\n=== Study 1: {wname} (Config A, chiplet_naive 16GiB/s, DDR4) ===")
        pts = []
        base_bw = None
        for cname, ccfg in cache_archs.items():
            m = {**common, **wcfg}
            if ccfg is not None:
                m["caches"] = ccfg
            npu, dsp, met = run_case(gem5, root, f"m-{wname}-{cname}", m)
            bw = npu["payload"]["bandwidth_Bps"] / 1e9
            if base_bw is None:
                base_bw = bw
            delta = (bw - base_bw) / base_bw * 100
            mr = npu["latency_ticks"]["mean_read"] / 1000
            p99 = npu["latency_ticks"]["p99_read"] / 1000
            dp95 = dsp["latency_ticks"]["p95_read"] / 1000
            pts.append({
                "name": cname, "npu_bw": bw, "dsp_p95": dp95,
                "sram_kib": ARCH_SRAM_KIB[cname], "npu_mean_rd": mr, "npu_p99_rd": p99,
            })
            print(
                f"  {cname:11s} | SRAM={ARCH_SRAM_KIB[cname]:4d}K | "
                f"NPU BW={bw:6.2f} GB/s ({delta:+6.1f}%) | "
                f"NPU rd={mr:5.1f}/{p99:4.0f}ns | DSP p95={dp95:4.0f}ns | {fmt_caches(met)}"
            )
        pf = [p["name"] for p in pareto_front(pts)]
        print(f"  -> Pareto front (max NPU BW, min DSP p95, min SRAM): {', '.join(pf)}")
        results[wname] = {"points": pts, "pareto_front": pf}
    return results


def run_warm_vs_cold(gem5, root):
    print("\n=== Study 2: Warm vs Cold Start (GEMM small, engine=schedule, mem_size=4MiB) ===")
    for label, vmode in (("COLD", "none"), ("SAMPLED", "sampled"), ("WARM", "final")):
        print(f"  -- {label} (verify_mode={vmode}) --")
        base_bw = None
        for cname, ccfg in (
            ("no_cache", None),
            ("L1_64K", {"initiators": {"npu": {"l1": {"size": "64KiB", "assoc": 4, "mshrs": 16}}}}),
            ("L2_512K", {"initiators": {"npu": {"l1": {"size": "64KiB", "assoc": 4, "mshrs": 16}, "l2": {"size": "512KiB", "assoc": 8, "mshrs": 32}}}}),
            ("L2_2M", {"initiators": {"npu": {"l1": {"size": "64KiB", "assoc": 4, "mshrs": 16}, "l2": {"size": "2MiB", "assoc": 16, "mshrs": 32}}}}),
        ):
            m = {
                "architecture": "chiplet_naive", "configuration": "config_a", "connection": "chiplet_naive",
                "engine": "schedule", "memory": "ddr4", "mem_size": "4MiB", "num_blocks": 8,
                "workload": {"type": "ai_kernel", "kernel": "gemm", "size": "small"},
                "initiators": {"dsp": {}, "npu": {"max_outstanding": 16}, "mcu": {}},
                "interconnect": DEFAULT_INTERCONNECT,
            }
            if ccfg:
                m["caches"] = ccfg
            npu, _, met = run_case(gem5, root, f"wc-{vmode}-{cname}", m, ("--verify-mode", vmode))
            bw = npu["payload"]["bandwidth_Bps"] / 1e9
            if base_bw is None:
                base_bw = bw
            delta = (bw - base_bw) / base_bw * 100
            mr = npu["latency_ticks"]["mean_read"] / 1000
            print(
                f"    {cname:8s} | BW={bw:6.2f} GB/s ({delta:+6.1f}%) | "
                f"mean_rd={mr:5.1f}ns | init={npu['requests']['init_completed']:5d} | {fmt_caches(met)}"
            )


def run_qwen_size_sweep(gem5, root):
    print("\n=== Study 3: Qwen2.5-0.5B Cold-Start Cache Size Sweep (1L INT4, 8 decode tokens, scale=0.1) ===")
    base_bw = None
    for cname, l2_size in (
        ("no_cache", None), ("L1_64K", "L1_ONLY"),
        ("L2_256K", "256KiB"), ("L2_512K", "512KiB"),
        ("L2_1M", "1MiB"), ("L2_2M", "2MiB"),
    ):
        m = {
            "architecture": "chiplet_naive", "configuration": "config_a", "connection": "chiplet_naive",
            "memory": "ddr4", "mem_size": "3MiB", "num_blocks": 8,
            "workload": {
                "type": "ai_inference", "model": "qwen2.5-0.5b", "phase": "prefill_decode",
                "precision": "int4", "prompt_len": 64, "decode_tokens": 8,
                "num_layers": 1, "scale_factor": 0.1, "verify_mode": "none",
            },
            "initiators": {"dsp": {}, "npu": {"max_outstanding": 16, "request_spacing": "1ns"}, "mcu": {}},
            "interconnect": DEFAULT_INTERCONNECT,
        }
        if l2_size == "L1_ONLY":
            m["caches"] = {"initiators": {"npu": {"l1": {"size": "64KiB", "assoc": 4, "mshrs": 16}}}}
        elif l2_size is not None:
            m["caches"] = {
                "initiators": {
                    "npu": {
                        "l1": {"size": "64KiB", "assoc": 4, "mshrs": 16},
                        "l2": {"size": l2_size, "assoc": 8, "mshrs": 32},
                    }
                }
            }
        npu, _, met = run_case(gem5, root, f"qwen-{cname}", m)
        bw = npu["payload"]["bandwidth_Bps"] / 1e9
        if base_bw is None:
            base_bw = bw
        delta = (bw - base_bw) / base_bw * 100
        dec = npu["phases_breakdown"]["decode"]
        pref = npu["phases_breakdown"]["prefill"]
        print(
            f"    {cname:8s} | Total={bw:6.2f} GB/s ({delta:+6.1f}%) | "
            f"Prefill={pref['bandwidth_GBps']:5.2f} Decode={dec['bandwidth_GBps']:5.2f} | "
            f"Dec rd={dec['mean_read_latency_ticks']/1000:5.1f}/{dec['p99_read_latency_ticks']/1000:4.0f}ns | "
            f"{fmt_caches(met)}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gem5", type=pathlib.Path, default=DEFAULT_GEM5)
    parser.add_argument(
        "--study",
        choices=("all", "matrix", "warm_cold", "qwen_sweep"),
        default="all",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="rapaf-cache-study-") as tmp:
        root = pathlib.Path(tmp)
        if args.study in ("all", "matrix"):
            run_arch_matrix(args.gem5, root)
        if args.study in ("all", "warm_cold"):
            run_warm_vs_cold(args.gem5, root)
        if args.study in ("all", "qwen_sweep"):
            run_qwen_size_sweep(args.gem5, root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
