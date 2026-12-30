#!/usr/bin/env python3
"""Focused end-to-end checks for the heterogeneous architecture runner.

Pass --gem5 with the binary built from this tree. Each scenario creates an
isolated output directory and checks the initiator's JSON report, rather than
replicating its state-machine implementation.
"""

import argparse
import json
import pathlib
import re
import subprocess
import tempfile
from contextlib import nullcontext


ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG = ROOT / "src" / "experiments" / "heterogeneous_architecture" / "run_dsp.py"
if not CONFIG.is_file():
    CONFIG = ROOT / "configs" / "heterogeneous_architecture" / "run_dsp.py"


def run(gem5, root, name, *args, expect_success=True):
    outdir = root / name
    outdir.mkdir()
    summary = outdir / "summary.json"
    command = [
        str(gem5), f"--outdir={outdir}", str(CONFIG), "--summary",
        str(summary), *args,
    ]
    completed = subprocess.run(command, text=True, capture_output=True)
    if expect_success and completed.returncode:
        raise AssertionError(
            f"{name} failed ({completed.returncode}):\n{completed.stdout}\n"
            f"{completed.stderr}"
        )
    if not expect_success:
        if completed.returncode == 0:
            raise AssertionError(f"{name} unexpectedly succeeded")
        return completed
    summaries = {}
    for role, path in (("dsp", summary), ("npu", outdir / "npu_summary.json"),
                       ("mcu", outdir / "mcu_summary.json")):
        with path.open() as handle:
            summaries[role] = json.load(handle)
        successful(summaries[role], f"{name}/{role}")
    return summaries


def successful(summary, scenario):
    requests = summary["requests"]
    assert summary["verification_passed"], (scenario, summary)
    assert requests["accepted"] > 0, (scenario, requests)
    for phase in ("", "init_", "work_reads_", "work_writes_", "verify_"):
        assert requests[f"{phase}accepted"] == requests[f"{phase}completed"], (
            scenario, phase, requests
        )
    latency = summary["latency_ticks"]
    for direction in ("read", "write"):
        p50, p95, p99, worst = (latency[f"{stat}_{direction}"]
                               for stat in ("p50", "p95", "p99", "max"))
        assert 0 < p50 <= p95 <= p99 <= worst, (scenario, direction, latency)


def check_hbm2_request_validation(gem5, root):
    wide = {"cache_line_size": 128, "num_blocks": 2,
            "initiators": {"dsp": {"request_size": 128, "stride": 128}}}
    for name, manifest in (
        ("wide-request", wide),
        ("strided-request", {"workload": {"type": "ai_kernel", "kernel": "gemm"},
                             "initiators": {"npu": {"num_blocks": 2, "stride": 96}}}),
        ("strided-block", {"workload": {"type": "ai_kernel", "kernel": "gemm"},
                           "initiators": {"npu": {"num_blocks": 2, "region_size": 4128}}}),
    ):
        config = root / f"{name}.json"
        config.write_text(json.dumps(manifest), encoding="utf-8")
        if name == "wide-request":
            run(gem5, root, "ddr4-wide-request", "--memory", "ddr4",
                "--config", str(config))
        invalid = run(gem5, root, f"hbm2-{name}", "--memory", "hbm2",
                      "--config", str(config), expect_success=False)
        assert invalid.returncode == 2, invalid.stderr
        assert "HBM2 requests must fit within a single 64-byte stripe" in invalid.stderr


def read_stats(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    section = blocks[-1] if blocks else text
    stats = {}
    for line in section.splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[0].startswith("#"):
            continue
        try:
            stats[fields[0]] = float(fields[1])
        except ValueError:
            continue
    return stats


def check_chiplet_naive(gem5, root):
    base_manifest = {
        "connection": "chiplet_naive",
        "memory": "simple",
        "num_blocks": 2,
        "interconnect": {
            "width": 16,
            "frontend_latency": 1,
            "forward_latency": 1,
            "response_latency": 1,
            "link_delay": "2ns",
            "link_bandwidth": "16GiB/s",
            "req_queue_size": 16,
            "resp_queue_size": 16,
            "flow_control": "none",
        },
    }

    fast_cfg = root / "chiplet-naive-fast.json"
    fast_cfg.write_text(json.dumps(base_manifest), encoding="utf-8")
    fast = run(gem5, root, "chiplet-naive-fast", "--config", str(fast_cfg))
    assert fast["dsp"]["connection"] == "chiplet_naive", fast["dsp"]["connection"]
    with (root / "chiplet-naive-fast" / "memory_metrics.json").open(encoding="utf-8") as handle:
        interconnect_meta = json.load(handle)["configuration"]["interconnect"]
    assert interconnect_meta["type"] == "NaiveChipletInterconnect", interconnect_meta
    fast_stats = read_stats(root / "chiplet-naive-fast" / "stats.txt")
    assert fast_stats.get("system.chiplet_link.packetsTraversed", 0) > 0, fast_stats
    assert fast_stats.get("system.chiplet_link.meanTraversalTicks", 0) > 0, fast_stats

    slow_manifest = json.loads(json.dumps(base_manifest))
    slow_manifest["interconnect"]["link_delay"] = "30ns"
    slow_cfg = root / "chiplet-naive-slow.json"
    slow_cfg.write_text(json.dumps(slow_manifest), encoding="utf-8")
    slow = run(gem5, root, "chiplet-naive-slow", "--config", str(slow_cfg))
    slow_stats = read_stats(root / "chiplet-naive-slow" / "stats.txt")
    assert (
        slow["dsp"]["latency_ticks"]["mean_read"]
        > fast["dsp"]["latency_ticks"]["mean_read"]
    ), (fast["dsp"]["latency_ticks"], slow["dsp"]["latency_ticks"])
    assert (
        slow["dsp"]["measurement"]["mean_block_ticks"]
        > fast["dsp"]["measurement"]["mean_block_ticks"]
    ), (fast["dsp"]["measurement"], slow["dsp"]["measurement"])
    assert (
        slow_stats["system.chiplet_link.meanTraversalTicks"]
        > fast_stats["system.chiplet_link.meanTraversalTicks"]
    ), (fast_stats["system.chiplet_link.meanTraversalTicks"],
        slow_stats["system.chiplet_link.meanTraversalTicks"])

    congested_manifest = json.loads(json.dumps(base_manifest))
    congested_manifest["interconnect"].update(
        link_delay="15ns",
        link_bandwidth="2GiB/s",
        req_queue_size=2,
        resp_queue_size=2,
    )
    congested_manifest["initiators"] = {
        "npu": {"max_outstanding": 8, "request_spacing": "1ps"},
    }
    congested_cfg = root / "chiplet-naive-congested.json"
    congested_cfg.write_text(json.dumps(congested_manifest), encoding="utf-8")
    run(gem5, root, "chiplet-naive-congested", "--config", str(congested_cfg))
    congested_stats = read_stats(root / "chiplet-naive-congested" / "stats.txt")
    assert congested_stats.get("system.chiplet_link.reqQueueFullStalls", 0) > 0, congested_stats
    assert congested_stats.get("system.chiplet_link.retryRequestsSent", 0) > 0, congested_stats
    assert congested_stats.get("system.chiplet_link.peakReqQueueOccupancy", 0) == 2, congested_stats

    for label, field, bad_value in (
        ("invalid-flow-control", "flow_control", "credit"),
        ("invalid-req-queue", "req_queue_size", 0),
    ):
        bad_manifest = json.loads(json.dumps(base_manifest))
        bad_manifest["interconnect"][field] = bad_value
        bad_cfg = root / f"chiplet-naive-{label}.json"
        bad_cfg.write_text(json.dumps(bad_manifest), encoding="utf-8")
        invalid = run(
            gem5, root, f"chiplet-naive-{label}", "--config", str(bad_cfg),
            expect_success=False,
        )
        assert invalid.returncode == 2, invalid.stderr
        assert field in invalid.stderr, invalid.stderr


def compare_memory_bandwidth(gem5, root):
    # Keep background DSP and MCU traffic short and leave headroom in the xbar.
    reads, writes, blocks = 256, 32, 32
    manifest = {
        "connection": "xbar",
        "num_blocks": 2,
        "interconnect": {"width": 64},
        "initiators": {"npu": {
            "num_blocks": blocks,
            "input_base": 0x100000,
            "output_base": 0x200000,
            "read_burst_count": reads,
            "write_burst_count": writes,
            "request_spacing": "1ps",
            "max_outstanding": 64,
        }},
    }
    config = root / "memory-bandwidth.json"
    config.write_text(json.dumps(manifest), encoding="utf-8")
    bandwidth = {}
    for memory in ("ddr4", "hbm2"):
        scenario = f"{memory}-bandwidth"
        npu = run(gem5, root, scenario, "--memory", memory, "--config", str(config))["npu"]
        assert npu["backend"] == memory, npu["backend"]
        assert npu["requests"]["work_reads_completed"] == reads * blocks, npu["requests"]
        assert npu["requests"]["work_writes_completed"] == writes * blocks, npu["requests"]
        assert npu["requests"]["peak_outstanding"] > 8, npu["requests"]
        bandwidth[memory] = npu["payload"]["bandwidth_Bps"] / 1e9
    print(f"NPU payload bandwidth in GB/s: DDR4 {bandwidth['ddr4']:.3f}, "
          f"HBM2 {bandwidth['hbm2']:.3f}")
    assert 0 < bandwidth["ddr4"] < bandwidth["hbm2"], bandwidth


def check_slm_inference(gem5, root):
    base = {
        "architecture": "crossbar",
        "configuration": "config_a",
        "connection": "xbar",
        "memory": "ddr4",
        "mem_size": "32MiB",
        "timeout": "50ms",
        "num_blocks": 2,
        "workload": {
            "type": "ai_inference",
            "model": "qwen2.5-0.5b",
            "phase": "prefill_decode",
            "precision": "int4",
            "prompt_len": 32,
            "decode_tokens": 2,
            "num_layers": 1,
            "scale_factor": 0.02,
            "verify_mode": "sampled",
        },
        "initiators": {"dsp": {}, "npu": {"max_outstanding": 8}, "mcu": {}},
    }
    for memory in ("ddr4", "hbm2"):
        cfg = dict(base, memory=memory)
        cfg_path = root / f"slm-{memory}.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        summaries = run(gem5, root, f"slm-xbar-{memory}", "--config", str(cfg_path))
        npu = summaries["npu"]
        assert npu["traffic_style"] == "ai_inference", npu["traffic_style"]
        assert "prefill" in npu["phases_breakdown"], npu
        assert "decode" in npu["phases_breakdown"], npu
        if memory == "hbm2":
            with (root / f"slm-xbar-{memory}" / "memory_metrics.json").open() as handle:
                channels = json.load(handle)["memory_systems"]["hbm2"]["pseudo_channels"]
            for name in ("dram", "dram_2"):
                reads = channels[name]["dram"]["read_bursts"]
                assert reads["supported"] and reads["value"] > 0, (name, reads)

    chiplet_fast = dict(
        base,
        architecture="chiplet_naive",
        connection="chiplet_naive",
        interconnect={
            "width": 16,
            "frontend_latency": 1,
            "forward_latency": 1,
            "response_latency": 1,
            "link_delay": "2ns",
            "link_bandwidth": "16GiB/s",
            "req_queue_size": 16,
            "resp_queue_size": 16,
            "flow_control": "none",
        },
    )
    chiplet_slow = json.loads(json.dumps(chiplet_fast))
    chiplet_slow["interconnect"]["link_delay"] = "20ns"
    fast_cfg = root / "slm-chiplet-fast.json"
    slow_cfg = root / "slm-chiplet-slow.json"
    fast_cfg.write_text(json.dumps(chiplet_fast), encoding="utf-8")
    slow_cfg.write_text(json.dumps(chiplet_slow), encoding="utf-8")
    fast_npu = run(gem5, root, "slm-chiplet-fast", "--config", str(fast_cfg))["npu"]
    slow_npu = run(gem5, root, "slm-chiplet-slow", "--config", str(slow_cfg))["npu"]
    assert slow_npu["latency_ticks"]["mean_read"] > fast_npu["latency_ticks"]["mean_read"], (
        fast_npu["latency_ticks"], slow_npu["latency_ticks"]
    )


def check_unified_scheduler(gem5, root):
    # 1. Config A running legacy synthetic + ai_kernel workloads via --engine=schedule
    sched_conv = run(
        gem5, root, "sched-config-a-conv",
        "--engine", "schedule", "--workload", "ai_kernel", "--kernel", "convolution",
        "--memory", "ddr4", "--connection", "xbar", "--num-blocks", "2",
    )
    assert sched_conv["dsp"]["traffic_style"] == "ai_inference"
    assert sched_conv["npu"]["verification_passed"]

    # 2. Custom multi-chiplet topology using ScheduleInitiatorAdapter across all 4 initiators
    outdir = root / "sched-custom-3die"
    outdir.mkdir()
    manifest_path = ROOT / "experiments" / "cases" / "custom-multichiplet-slm.json"
    cmd = [str(gem5), f"--outdir={outdir}", str(CONFIG), "--config", str(manifest_path)]
    completed = subprocess.run(cmd, text=True, capture_output=True)
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    for iid in ("slm_npu", "pipe_npu", "dsp_0", "mcu_0"):
        with (outdir / f"{iid}_summary.json").open() as handle:
            summary = json.load(handle)
        successful(summary, f"sched-custom-3die/{iid}")


def check_custom_caches(gem5, root):
    # 1. Config A Qwen SLM with private L1 (no_write_allocate) + exclusive L2 (BRRIP) + shared LLC (TreePLRU)
    cached_manifest = ROOT / "experiments" / "cases" / "qwen-slm-cached.json"
    summaries = run(gem5, root, "slm-cached", "--config", str(cached_manifest))
    assert summaries["npu"]["verification_passed"]
    with (root / "slm-cached" / "memory_metrics.json").open() as handle:
        metrics = json.load(handle)
    caches = metrics.get("caches", {})
    for cname in ("npu_l1", "npu_l2", "dsp_l1", "shared_ai_rt_llc"):
        assert cname in caches, (cname, caches.keys())
        assert caches[cname]["overall_accesses"] > 0, (cname, caches[cname])

    # 2. Config A traffic-class auto caches (dsp_l1 + mcu_l1, uncached npu)
    auto_manifest = ROOT / "experiments" / "cases" / "qwen-slm-auto-qos.json"
    auto_summaries = run(gem5, root, "slm-auto-qos", "--config", str(auto_manifest))
    assert auto_summaries["npu"]["verification_passed"]
    with (root / "slm-auto-qos" / "memory_metrics.json").open() as handle:
        auto_met = json.load(handle)
    assert set(auto_met.get("caches", {}).keys()) == {"dsp_l1", "mcu_l1"}, auto_met.get("caches")
    assert auto_met["initiators"]["dsp"]["traffic_class"] == "latency_sensitive"
    assert auto_met["initiators"]["npu"]["traffic_class"] == "bandwidth_starving"

    # 3. Reject split cache on 1-port initiator and write_through policy
    for bad_name, bad_cache in (
        ("bad-wt", {"initiators": {"npu": {"l1": {"size": "32KiB", "write_policy": "write_through"}}}}),
        ("bad-split", {"initiators": {"npu": {"structure": "split", "l1i": {"size": "32KiB"}, "l1d": {"size": "32KiB"}}}}),
    ):
        cfg = {"memory": "simple", "num_blocks": 2, "caches": bad_cache}
        cfg_path = root / f"{bad_name}.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        res = run(gem5, root, bad_name, "--config", str(cfg_path), expect_success=False)
        assert res.returncode == 2, (bad_name, res.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gem5", type=pathlib.Path, required=True)
    parser.add_argument("--smoke", action="store_true",
                        help="run only the SimpleMemory crossbar scenario")
    parser.add_argument("--keep-output", action="store_true")
    args = parser.parse_args()
    if not args.gem5.is_file():
        parser.error(f"not a file: {args.gem5}")

    prefix = "gem5-heterogeneous-architecture-"
    output = (nullcontext(tempfile.mkdtemp(prefix=prefix)) if args.keep_output
              else tempfile.TemporaryDirectory(prefix=prefix))
    with output as directory:
        root = pathlib.Path(directory)
        if args.keep_output:
            print(f"Acceptance output: {root}", flush=True)
        direct = run(
            args.gem5, root, "config-a", "--connection", "xbar", "--memory", "simple",
            "--num-blocks", "2",
            "--max-outstanding", "1",
        )["dsp"]
        assert direct["connection"] == "xbar"
        assert direct["requests"]["peak_outstanding"] == 1
        if args.smoke:
            return

        backpressure = run(
            args.gem5, root, "backpressure", "--connection", "xbar",
            "--num-blocks", "2", "--max-outstanding", "8",
            "--request-spacing", "1ps", "--simple-bandwidth", "1GiB/s",
        )["dsp"]
        assert backpressure["requests"]["retry_callbacks"] > 0
        assert backpressure["requests"]["peak_outstanding"] <= 8

        ddr = run(
            args.gem5, root, "ddr4", "--memory", "ddr4",
            "--connection", "xbar", "--num-blocks", "3",
            "--max-outstanding", "8", "--request-spacing", "1ps",
        )["dsp"]
        assert ddr["requests"]["peak_outstanding"] > 1

        run(
            args.gem5, root, "hbm2", "--memory", "hbm2", "--connection", "xbar",
            "--num-blocks", "3", "--max-outstanding", "8", "--request-spacing", "1ps",
        )
        with (root / "hbm2" / "memory_metrics.json").open() as handle:
            channels = json.load(handle)["memory_systems"]["hbm2"]["pseudo_channels"]
        for name in ("dram", "dram_2"):
            reads = channels[name]["dram"]["read_bursts"]
            assert reads["supported"] and reads["value"] > 0, (name, reads)
            assert reads["native_stat"] == f"system.memory.{name}.readBursts", reads
        check_hbm2_request_validation(args.gem5, root)

        fast = run(
            args.gem5, root, "fast", "--num-blocks", "2",
            "--simple-latency", "10ns",
        )["dsp"]
        slow = run(
            args.gem5, root, "slow", "--num-blocks", "2",
            "--simple-latency", "100ns",
        )["dsp"]
        assert (
            slow["measurement"]["mean_block_ticks"]
            > fast["measurement"]["mean_block_ticks"]
        )

        invalid = run(
            args.gem5, root, "invalid", "--request-size", "96",
            expect_success=False,
        )
        assert "request size" in invalid.stderr

        run(
            args.gem5, root, "long-gaps", "--num-blocks", "2",
            "--timeout", "5us", "--compute-delay", "50us", "--idle-gap", "50us",
        )

        timeout = run(
            args.gem5, root, "timeout", "--timeout", "50us",
            "--simple-latency", "1ms", expect_success=False,
        )
        assert timeout.returncode == 1
        assert "request-progress timeout" in timeout.stdout
        assert "completed=0" in timeout.stdout
        assert re.search(
            r"outstanding=\d+, waiting for retry=(yes|no)", timeout.stdout
        )

        for memory in ("simple", "ddr4", "hbm2"):
            kernels = ("convolution", "gemm")
            if memory == "simple":
                kernels += ("attention", "rnn")
            for kernel in kernels:
                scenario = f"{kernel}-{memory}"
                npu = run(
                    args.gem5, root, scenario, "--num-blocks", "2", "--memory", memory,
                    "--connection", "xbar", "--workload", "ai_kernel", "--kernel", kernel,
                )["npu"]
                assert npu["traffic_style"] == kernel, npu["traffic_style"]
                assert npu["backend"] == memory, npu["backend"]

        compare_memory_bandwidth(args.gem5, root)
        check_chiplet_naive(args.gem5, root)
        check_slm_inference(args.gem5, root)
        check_unified_scheduler(args.gem5, root)
        check_custom_caches(args.gem5, root)


if __name__ == "__main__":
    main()
