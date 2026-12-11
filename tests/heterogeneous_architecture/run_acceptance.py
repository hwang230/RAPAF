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
import sys
import tempfile
from contextlib import nullcontext


ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPERIMENTS_SCRIPT = ROOT / "src" / "experiments" / "experiments.py"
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


def check_modular_extensions(gem5, root):
    manifest = {
        "architecture": "chiplet_custom",
        "configuration": "custom",
        "connection": "chiplet_custom",
        "memory": "simple",
        "mem_size": "16MiB",
        "simple_latency": "30ns",
        "simple_bandwidth": "12.8GiB/s",
        "num_blocks": 4,
        "system": {
            "name": "acceptance_2die_modular",
            "chiplets": {
                "die0": {"width": 16, "frontend_latency": 1, "forward_latency": 1, "response_latency": 1},
                "mem_die": {"width": 16, "frontend_latency": 1, "forward_latency": 1, "response_latency": 1},
            },
            "memory_chiplet": "mem_die",
            "links": [
                {
                    "name": "link_die0_mem",
                    "src": "die0",
                    "dst": "mem_die",
                    "link_delay": "5ns",
                    "link_bandwidth": "16GiB/s",
                    "req_queue_size": 4,
                    "resp_queue_size": 4,
                    "flow_control": "none",
                }
            ],
            "initiators": {
                "npu_0": {
                    "role": "npu",
                    "chiplet": "die0",
                    "traffic_class": "bandwidth",
                    "workload": {"type": "ai_kernel", "kernel": "gemm", "size": "small"},
                    "num_blocks": 4,
                    "max_outstanding": 32,
                    "min_outstanding": 4,
                    "adapt_mode": "aimd",
                    "adapt_signal": "combined",
                    "adapt_interval": "500ns",
                    "adapt_high_threshold": 0.25,
                    "adapt_low_threshold": 0.05,
                    "auto_address": True,
                },
                "dsp_0": {
                    "role": "dsp",
                    "chiplet": "die0",
                    "traffic_class": "realtime",
                    "latency_sensitive": True,
                    "start_offset": "2us",
                    "num_blocks": 4,
                    "workload": {"type": "synthetic"},
                    "auto_address": True,
                },
            },
        },
        "qos_contracts": [
            {
                "name": "rt_p95_hard",
                "target": "class:realtime",
                "mode": "hard",
                "metric": "p95_read_latency_ns",
                "op": "<=",
                "threshold": 500.0,
            },
            {
                "name": "bw_min_best_effort",
                "target": "class:bandwidth",
                "mode": "best_effort",
                "metric": "bandwidth_GBps",
                "op": ">=",
                "threshold": 1.0,
            },
        ],
    }
    manifest_path = root / "modular-extensions-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    outdir = root / "modular-extensions-run"
    completed = subprocess.run(
        [
            sys.executable,
            str(EXPERIMENTS_SCRIPT),
            "run",
            "--manifest",
            str(manifest_path),
            "--gem5",
            str(gem5),
            "--output",
            str(outdir),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"modular-extensions failed ({completed.returncode}):\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    result = json.loads((outdir / "results.json").read_text(encoding="utf-8"))
    assert result["simulation_passed"] is True, result
    assert result["qos_passed"] is True, result.get("qos")
    assert result["qos"]["contracts_evaluated"] == 2, result["qos"]
    assert result["fairness"]["initiator_count"] == 2, result["fairness"]
    assert result["fairness"]["jains_bandwidth_index"] > 0, result["fairness"]
    for iid in ("npu_0", "dsp_0"):
        summary = result["initiators"][iid]
        assert summary["verification_passed"] == 1, (iid, summary)
        successful(summary, f"modular-extensions/{iid}")
    assert result["initiators"]["npu_0"]["adaptive"]["mode"] == "aimd"
    assert result["initiators"]["dsp_0"]["adaptive"]["start_offset_ticks"] > 0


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
        check_modular_extensions(args.gem5, root)


if __name__ == "__main__":
    main()
