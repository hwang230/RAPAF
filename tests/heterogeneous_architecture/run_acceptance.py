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


def run_chiplet(gem5, root, name, initiators, interconnect):
    config = root / f"{name}.json"
    config.write_text(json.dumps({
        "connection": "chiplet_naive",
        "memory": "simple",
        "simple_bandwidth": "128GiB/s",
        "num_blocks": 2,
        "initiators": initiators,
        "interconnect": {"width": 64, "flow_control": "none", **interconnect},
    }), encoding="utf-8")
    summaries = run(gem5, root, name, "--config", str(config))
    assert all(summary["connection"] == "chiplet_naive"
               for summary in summaries.values()), name

    stats_path = root / name / "stats.txt"
    stats = dict(re.findall(
        r"^(simFreq|system\.chiplet_link\.\w+)[ \t]+(\S+)",
        stats_path.read_text(encoding="utf-8"), re.MULTILINE,
    ))
    link = {counter: int(stats[f"system.chiplet_link.{counter}"])
            for counter in ("packetsTraversed", "reqQueueFullStalls",
                            "retryRequestsSent", "peakReqQueueOccupancy")}
    accepted = sum(s["requests"]["accepted"] for s in summaries.values())
    assert link["packetsTraversed"] == 2 * accepted, (name, link, accepted)
    return summaries, link, int(stats["simFreq"])


def check_chiplet(gem5, root):
    roles = ("dsp", "npu", "mcu")
    sparse = {role: {"max_outstanding": 1, "request_spacing": "500ns"}
              for role in roles}
    roomy = {"link_bandwidth": "128GiB/s", "req_queue_size": 64,
             "resp_queue_size": 64}
    short_delay_ns, long_delay_ns = 2, 12
    near, near_link, frequency = run_chiplet(
        gem5, root, "chiplet-near", sparse,
        {**roomy, "link_delay": f"{short_delay_ns}ns"},
    )
    far, far_link, _ = run_chiplet(
        gem5, root, "chiplet-far", sparse,
        {**roomy, "link_delay": f"{long_delay_ns}ns"},
    )
    assert near_link["reqQueueFullStalls"] == far_link["reqQueueFullStalls"] == 0, (
        near_link, far_link
    )
    expected_ns = 2 * (long_delay_ns - short_delay_ns)
    for role in roles:
        latency_delta = (far[role]["latency_ticks"]["mean_read"]
                         - near[role]["latency_ticks"]["mean_read"])
        delta_ns = latency_delta * 1e9 / frequency
        # Allow for crossbar clock rounding and incidental initiator contention.
        assert abs(delta_ns - expected_ns) <= 2, (role, delta_ns, expected_ns)
        print(f"Chiplet {role} round-trip read latency increase: {delta_ns:.3f} ns")

    burst = {"npu": {
        "num_blocks": 8,
        "read_burst_count": 64,
        "write_burst_count": 16,
        "request_spacing": "1ps",
        "max_outstanding": 32,
    }}
    wide, wide_link, _ = run_chiplet(
        gem5, root, "chiplet-roomy", burst, {**roomy, "link_delay": "5ns"},
    )
    depth = 2
    narrow, narrow_link, _ = run_chiplet(gem5, root, "chiplet-constrained", burst, {
        "link_delay": "5ns",
        "link_bandwidth": "2GiB/s",
        "req_queue_size": depth,
        "resp_queue_size": depth,
    })
    stalls = narrow_link["reqQueueFullStalls"]
    assert stalls > wide_link["reqQueueFullStalls"], (wide_link, narrow_link)
    assert narrow_link["retryRequestsSent"] == stalls, narrow_link
    assert narrow_link["peakReqQueueOccupancy"] == depth, narrow_link
    for role in roles:
        wide_requests = wide[role]["requests"]["accepted"]
        narrow_requests = narrow[role]["requests"]["accepted"]
        assert wide_requests == narrow_requests, (role, wide_requests, narrow_requests)
    for role in ("dsp", "mcu"):
        wide_latency = wide[role]["latency_ticks"]["mean_read"]
        narrow_latency = narrow[role]["latency_ticks"]["mean_read"]
        assert narrow_latency > wide_latency, (role, wide_latency, narrow_latency)
    print(f"Constrained chiplet request stalls: {stalls}, "
          f"retry notifications: {narrow_link['retryRequestsSent']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gem5", type=pathlib.Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true",
                      help="run only the SimpleMemory crossbar scenario")
    mode.add_argument("--chiplet", action="store_true",
                      help="also check the naive interconnect (requires ChipletLink)")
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
        if args.chiplet:
            check_chiplet(args.gem5, root)


if __name__ == "__main__":
    main()
