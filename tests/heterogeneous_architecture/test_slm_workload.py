#!/usr/bin/env python3
"""Pure-Python unit tests for Qwen SLM workload modeling and suite planning."""

import json
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HETERO_DIR = REPO_ROOT / "src" / "experiments" / "heterogeneous_architecture"
EXP_DIR = REPO_ROOT / "src" / "experiments"
for p in (str(HETERO_DIR), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import experiments  # noqa: E402
from slm_workloads import (  # noqa: E402
    build_qwen_schedule,
    compute_slm_window_layout,
    load_slm_schedule,
    validate_slm_schedule,
    write_slm_schedule_tsv,
)


class TestSlmWorkloads(unittest.TestCase):
    def test_qwen25_prefill_decode_kv_growth_and_precision(self):
        int4 = build_qwen_schedule(
            model="Qwen/Qwen2.5-0.5B",
            phase="prefill_decode",
            prompt_len=128,
            decode_tokens=4,
            precision="int4",
            num_layers=2,
        )
        fp16 = build_qwen_schedule(
            model="Qwen/Qwen2.5-0.5B",
            phase="prefill_decode",
            prompt_len=128,
            decode_tokens=4,
            precision="fp16",
            num_layers=2,
        )
        validate_slm_schedule(int4)
        validate_slm_schedule(fp16)

        # 2 layers * 4 ops/layer * (1 prefill + 4 decode) = 40 ops
        self.assertEqual(int4["summary"]["num_ops"], 40)
        self.assertEqual(int4["summary"]["prefill_ops"], 8)
        self.assertEqual(int4["summary"]["decode_ops"], 32)
        # FP16 weights are 4x larger than INT4 weights -> strictly more total read requests.
        self.assertGreater(
            fp16["summary"]["total_read_requests"],
            int4["summary"]["total_read_requests"] * 3,
        )

        # Verify decode KV-cache reads grow monotonically with decode step for layer 0.
        kv_reads_by_step = [
            op["kv_reads"]
            for op in int4["ops"]
            if op["phase"] == "decode" and op["layer"] == 0 and op["op_name"] == "gqa_attn"
        ]
        self.assertEqual(len(kv_reads_by_step), 4)
        self.assertTrue(all(kv_reads_by_step[i] < kv_reads_by_step[i + 1] for i in range(3)))

    def test_qwen3_preset_and_lm_head(self):
        sched = build_qwen_schedule(
            model="Qwen/Qwen3-0.6B",
            phase="decode",
            prompt_len=64,
            decode_tokens=2,
            precision="int8",
            num_layers=1,
            include_lm_head=True,
        )
        validate_slm_schedule(sched)
        # 2 decode steps * (4 layer ops + 1 lm_head) = 10 ops
        self.assertEqual(sched["summary"]["num_ops"], 10)
        lm_ops = [op for op in sched["ops"] if op["op_name"] == "lm_head"]
        self.assertEqual(len(lm_ops), 2)
        self.assertGreater(lm_ops[0]["weight_reads"], 0)

    def test_window_layout_alignment_and_non_overlap(self):
        layout = compute_slm_window_layout(64 * 1024 * 1024, cache_line_size=64)
        windows = [
            (layout["weight_base"], layout["weight_window_size"]),
            (layout["act_base"], layout["act_window_size"]),
            (layout["kv_base"], layout["kv_window_size"]),
            (layout["output_base"], layout["output_window_size"]),
        ]
        for base, size in windows:
            self.assertGreaterEqual(base, 0x100000)  # strictly above DSP/MCU regions
            self.assertEqual(base % 64, 0)
            self.assertEqual(size % 64, 0)
            self.assertLessEqual(base + size, 64 * 1024 * 1024)
        for i in range(len(windows)):
            for j in range(i):
                s1, l1 = windows[i]
                s2, l2 = windows[j]
                self.assertFalse(s1 < s2 + l2 and s2 < s1 + l1)

        with self.assertRaises(ValueError):
            compute_slm_window_layout(512 * 1024, cache_line_size=64)

    def test_checked_in_schedule_and_tsv_roundtrip(self):
        sched_path = (
            REPO_ROOT
            / "experiments"
            / "workloads"
            / "qwen2.5-0.5b-prefill128-decode8-int4-2l.json"
        )
        sched = load_slm_schedule(sched_path)
        with tempfile.TemporaryDirectory() as tmp:
            tsv = write_slm_schedule_tsv(
                sched, pathlib.Path(tmp) / "slm_ops.tsv", max_outstanding_override=8
            )
            lines = tsv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), sched["summary"]["num_ops"] + 1)
            first_row = lines[1].split("\t")
            self.assertEqual(first_row[13], "8")

    def test_suite_slm_qwen_plan_grid(self):
        suite_path = REPO_ROOT / "experiments" / "cases" / "suite-slm-qwen.json"
        points = experiments.plan_grid(suite_path)
        # 3 memories * 3 phases * 2 link_delays = 18 chiplet_naive + 9 crossbar references = 27
        self.assertEqual(len(points), 27)
        arches = {pt["manifest"]["architecture"] for pt in points}
        self.assertEqual(arches, {"chiplet_naive", "crossbar"})
        phases = {pt["manifest"]["workload"]["phase"] for pt in points}
        self.assertEqual(phases, {"prefill", "decode", "prefill_decode"})


if __name__ == "__main__":
    unittest.main()
