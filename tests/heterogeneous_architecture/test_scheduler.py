#!/usr/bin/env python3
"""Unit tests for the unified modular RAPAF scheduler and ScheduleInitiatorAdapter."""

import json
import pathlib
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HETERO_DIR = REPO_ROOT / "src" / "experiments" / "heterogeneous_architecture"
if str(HETERO_DIR) not in sys.path:
    sys.path.insert(0, str(HETERO_DIR))

from scheduler import (  # noqa: E402
    SCHEDULE_BUILDERS,
    parse_latency_to_ns,
    register_schedule_builder,
    resolve_schedule,
    write_schedule_tsv,
)
from system_builder import normalize_system_spec  # noqa: E402


class TestUnifiedScheduler(unittest.TestCase):
    def test_synthetic_and_ai_kernel_to_schedule(self):
        dsp_sched = resolve_schedule({"type": "synthetic", "num_blocks": 3}, role="dsp")
        self.assertEqual(dsp_sched["summary"]["num_ops"], 3)
        self.assertEqual(dsp_sched["ops"][0]["idle_gap_ns"], 1000)
        self.assertEqual(dsp_sched["ops"][-1]["idle_gap_ns"], 0)
        self.assertEqual(dsp_sched["ops"][0]["compute_delay_ns"], 100)

        conv_sched = resolve_schedule(
            {"type": "ai_kernel", "kernel": "convolution", "num_blocks": 2}, role="npu"
        )
        self.assertEqual(conv_sched["summary"]["num_ops"], 2)
        self.assertGreater(conv_sched["ops"][0]["weight_reads"], 0)
        self.assertGreater(conv_sched["ops"][0]["activation_reads"], 0)

    def test_pipeline_and_custom_op_and_plugin_builder(self):
        pipe = resolve_schedule({
            "type": "pipeline",
            "stages": [
                {"type": "ai_kernel", "kernel": "convolution", "num_blocks": 2, "stage_gap": "250ns"},
                {"type": "ai_kernel", "kernel": "gemm", "num_blocks": 2},
                {"type": "custom_op", "ops": [
                    {"phase": "post", "op_name": "norm", "activation_reads": 4, "output_writes": 4, "compute_delay": "20ns"}
                ]},
            ],
        })
        self.assertEqual(pipe["summary"]["num_ops"], 5)
        self.assertEqual(pipe["ops"][1]["idle_gap_ns"], 250)
        self.assertEqual(pipe["ops"][4]["op_name"], "norm")

        def _custom_builder(spec, **_):
            return resolve_schedule({
                "type": "custom_op",
                "ops": [{"op_name": "my_plugin", "activation_reads": spec.get("n", 2), "output_writes": 1}],
            })

        register_schedule_builder("unit_test_plugin", _custom_builder, overwrite=True)
        try:
            sched = resolve_schedule({"type": "unit_test_plugin", "n": 7})
            self.assertEqual(sched["ops"][0]["activation_reads"], 7)
            self.assertEqual(sched["ops"][0]["op_name"], "my_plugin")
        finally:
            SCHEDULE_BUILDERS.pop("unit_test_plugin", None)

    def test_16_column_tsv_serialization(self):
        sched = resolve_schedule({"type": "synthetic", "num_blocks": 2}, role="dsp")
        with tempfile.TemporaryDirectory() as tmp:
            tsv = write_schedule_tsv(sched, pathlib.Path(tmp) / "dsp_ops.tsv")
            lines = tsv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(len(lines[0].split("\t")), 16)
            self.assertEqual(lines[1].split("\t")[15], "1000")
            self.assertEqual(lines[2].split("\t")[15], "0")

    def test_custom_multichiplet_slm_manifest_normalization(self):
        manifest_path = REPO_ROOT / "experiments" / "cases" / "custom-multichiplet-slm.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for memory in ("ddr4", "hbm2"):
            m = dict(manifest, memory=memory)
            norm = normalize_system_spec(m)
            self.assertEqual(set(norm["initiators"]), {"slm_npu", "pipe_npu", "dsp_0", "mcu_0"})
            # Verify all 4 scheduled initiators received disjoint aligned windows.
            seen = []
            for iid, spec in norm["initiators"].items():
                for b_key, s_key in (
                    ("weight_base", "weight_window_size"),
                    ("act_base", "act_window_size"),
                    ("kv_base", "kv_window_size"),
                    ("output_base", "output_window_size"),
                ):
                    start = spec[b_key]
                    end = start + spec[s_key]
                    self.assertEqual(start % 64, 0)
                    for ps, pe, owner in seen:
                        self.assertFalse(start < pe and ps < end, f"{iid} overlaps {owner}")
                    seen.append((start, end, iid))

    def test_latency_parser(self):
        self.assertEqual(parse_latency_to_ns("0ns"), 0)
        self.assertEqual(parse_latency_to_ns("1us"), 1000)
        self.assertEqual(parse_latency_to_ns("2ms"), 2_000_000)
        self.assertEqual(parse_latency_to_ns("1ps", allow_zero=False), 1)


if __name__ == "__main__":
    unittest.main()
