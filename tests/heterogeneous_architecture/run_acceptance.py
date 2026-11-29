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
    with summary.open() as handle:
        return json.load(handle)


def successful(summary):
    requests = summary["requests"]
    assert summary["verification_passed"], summary
    assert 0 < requests["accepted"] == requests["completed"], requests
    assert requests["init_accepted"] == requests["init_completed"]
    assert requests["work_reads_accepted"] == requests["work_reads_completed"]
    assert requests["work_writes_accepted"] == requests["work_writes_completed"]
    assert requests["verify_accepted"] == requests["verify_completed"]
    latency = summary["latency_ticks"]
    for direction in ("read", "write"):
        p50, p95, p99, worst = (latency[f"{stat}_{direction}"]
                               for stat in ("p50", "p95", "p99", "max"))
        assert 0 < p50 <= p95 <= p99 <= worst, (direction, latency)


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
            successful(run(gem5, root, "ddr4-wide-request", "--memory", "ddr4",
                           "--config", str(config)))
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
        dsp = run(gem5, root, scenario, "--memory", memory, "--config", str(config))
        successful(dsp)
        npu = json.loads((root / scenario / "npu_summary.json").read_text(encoding="utf-8"))
        successful(npu)
        assert npu["backend"] == memory, npu["backend"]
        assert npu["requests"]["work_reads_completed"] == reads * blocks, npu["requests"]
        assert npu["requests"]["work_writes_completed"] == writes * blocks, npu["requests"]
        assert npu["requests"]["peak_outstanding"] > 8, npu["requests"]
        bandwidth[memory] = npu["payload"]["bandwidth_Bps"] / 1e9
    print(f"NPU payload bandwidth in GB/s: DDR4 {bandwidth['ddr4']:.3f}, "
          f"HBM2 {bandwidth['hbm2']:.3f}")
    assert 0 < bandwidth["ddr4"] < bandwidth["hbm2"], bandwidth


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
        )
        successful(direct)
        assert direct["connection"] == "xbar"
        assert direct["requests"]["peak_outstanding"] == 1
        if args.smoke:
            return

        backpressure = run(
            args.gem5, root, "backpressure", "--connection", "xbar",
            "--num-blocks", "2", "--max-outstanding", "8",
            "--request-spacing", "1ps", "--simple-bandwidth", "1GiB/s",
        )
        successful(backpressure)
        assert backpressure["requests"]["retry_callbacks"] > 0
        assert backpressure["requests"]["peak_outstanding"] <= 8

        ddr = run(
            args.gem5, root, "ddr4", "--memory", "ddr4",
            "--connection", "xbar", "--num-blocks", "3",
            "--max-outstanding", "8", "--request-spacing", "1ps",
        )
        successful(ddr)
        assert ddr["requests"]["peak_outstanding"] > 1

        hbm = run(
            args.gem5, root, "hbm2", "--memory", "hbm2", "--connection", "xbar",
            "--num-blocks", "3", "--max-outstanding", "8", "--request-spacing", "1ps",
        )
        successful(hbm)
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
        )
        slow = run(
            args.gem5, root, "slow", "--num-blocks", "2",
            "--simple-latency", "100ns",
        )
        successful(fast)
        successful(slow)
        assert (
            slow["measurement"]["mean_block_ticks"]
            > fast["measurement"]["mean_block_ticks"]
        )

        invalid = run(
            args.gem5, root, "invalid", "--request-size", "96",
            expect_success=False,
        )
        assert "request size" in invalid.stderr

        long_gaps = run(
            args.gem5, root, "long-gaps", "--num-blocks", "2",
            "--timeout", "5us", "--compute-delay", "50us", "--idle-gap", "50us",
        )
        successful(long_gaps)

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
                dsp = run(
                    args.gem5, root, scenario, "--num-blocks", "2", "--memory", memory,
                    "--connection", "xbar", "--workload", "ai_kernel", "--kernel", kernel,
                )
                successful(dsp)
                with (root / scenario / "npu_summary.json").open() as handle:
                    npu = json.load(handle)
                successful(npu)
                assert npu["traffic_style"] == kernel, npu["traffic_style"]
                assert npu["backend"] == memory, npu["backend"]

        compare_memory_bandwidth(args.gem5, root)


if __name__ == "__main__":
    main()
