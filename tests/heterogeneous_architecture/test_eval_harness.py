#!/usr/bin/env python3
"""Unit tests for fairness/interference telemetry and dynamic sweep axes."""

import json
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "src" / "experiments"
HET_ARCH_DIR = EXPERIMENTS_DIR / "heterogeneous_architecture"
for _dir in (str(EXPERIMENTS_DIR), str(HET_ARCH_DIR)):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

import experiments as exp
from fairness import compute_fairness_metrics, jains_fairness_index


def _make_summary(
    *,
    bandwidth_Bps=1e9,
    bytes_read=4096,
    bytes_written=4096,
    work_reads_completed=64,
    work_writes_completed=64,
    attempts=200,
    accepted=192,
    completed=192,
    rejected_attempts=8,
    mean_read=150_000,
    p50_read=140_000,
    p95_read=210_000,
    p99_read=280_000,
    mean_write=120_000,
    elapsed_ticks=10_000_000,
    payload_seed=42,
):
    payload = {
        "bytes_read": bytes_read,
        "bytes_written": bytes_written,
    }
    if bandwidth_Bps is not None:
        payload["bandwidth_Bps"] = bandwidth_Bps
    return {
        "verification_passed": 1,
        "parameters": {"payload_seed": payload_seed},
        "requests": {
            "attempts": attempts,
            "accepted": accepted,
            "completed": completed,
            "rejected_attempts": rejected_attempts,
            "work_reads_completed": work_reads_completed,
            "work_writes_completed": work_writes_completed,
        },
        "payload": payload,
        "latency_ticks": {
            "mean_read": mean_read,
            "max_read": p99_read,
            "mean_write": mean_write,
            "max_write": mean_write,
            "p50_read": p50_read,
            "p95_read": p95_read,
            "p99_read": p99_read,
            "p50_write": mean_write,
            "p95_write": mean_write,
            "p99_write": mean_write,
        },
        "measurement": {"elapsed_ticks": elapsed_ticks},
    }


class FairnessTelemetryTests(unittest.TestCase):
    def test_jains_equal_shares_identity(self):
        for n in (1, 2, 3, 5, 8):
            summaries = {
                f"init_{i}": _make_summary(
                    bandwidth_Bps=2.5e9,
                    work_reads_completed=100,
                    work_writes_completed=50,
                )
                for i in range(n)
            }
            metrics = compute_fairness_metrics(summaries)
            self.assertEqual(metrics["initiator_count"], n)
            self.assertAlmostEqual(metrics["jains_bandwidth_index"], 1.0, places=12)
            self.assertAlmostEqual(
                metrics["jains_request_completion_index"], 1.0, places=12
            )
            for init_id in summaries:
                self.assertAlmostEqual(
                    metrics["bandwidth_share"][init_id], 1.0 / n, places=12
                )

    def test_jains_single_dominator_identity(self):
        for n in (2, 3, 4, 6):
            summaries = {}
            for i in range(n):
                active = i == 0
                summaries[f"agent_{i}"] = _make_summary(
                    bandwidth_Bps=8.8e9 if active else 0.0,
                    work_reads_completed=512 if active else 0,
                    work_writes_completed=128 if active else 0,
                )
            metrics = compute_fairness_metrics(summaries)
            self.assertEqual(metrics["initiator_count"], n)
            self.assertAlmostEqual(
                metrics["jains_bandwidth_index"], 1.0 / n, places=12
            )
            self.assertAlmostEqual(
                metrics["jains_request_completion_index"], 1.0 / n, places=12
            )
            self.assertAlmostEqual(metrics["bandwidth_share"]["agent_0"], 1.0, places=12)
            for i in range(1, n):
                self.assertEqual(metrics["bandwidth_share"][f"agent_{i}"], 0.0)

    def test_jains_k_of_n_equal_identity_and_order_invariance(self):
        self.assertAlmostEqual(jains_fairness_index([4.0, 4.0, 0.0, 0.0, 0.0]), 2.0 / 5.0, places=12)
        a = {
            "dsp": _make_summary(bandwidth_Bps=0.51e9, work_reads_completed=64, work_writes_completed=64),
            "npu": _make_summary(bandwidth_Bps=8.95e9, work_reads_completed=2048, work_writes_completed=512),
            "mcu": _make_summary(bandwidth_Bps=0.04e9, work_reads_completed=8, work_writes_completed=8),
        }
        b = {"mcu": a["mcu"], "dsp": a["dsp"], "npu": a["npu"]}
        self.assertEqual(compute_fairness_metrics(a), compute_fairness_metrics(b))

    def test_latency_spread_tail_amplification_and_interference_shares(self):
        summaries = {
            "dsp": _make_summary(
                bandwidth_Bps=0.5e9,
                attempts=200,
                rejected_attempts=20,
                mean_read=160_000,
                p50_read=150_000,
                p95_read=255_000,
                p99_read=320_000,
            ),
            "npu": _make_summary(
                bandwidth_Bps=8.5e9,
                attempts=4000,
                rejected_attempts=160,
                mean_read=200_000,
                p50_read=180_000,
                p95_read=300_000,
                p99_read=360_000,
            ),
            "mcu": _make_summary(
                bandwidth_Bps=0.1e9,
                attempts=100,
                rejected_attempts=20,
                mean_read=320_000,
                p50_read=248_000,
                p95_read=496_000,
                p99_read=640_000,
            ),
        }
        metrics = compute_fairness_metrics(summaries, tick_frequency_hz=1e12)
        self.assertAlmostEqual(metrics["read_latency_spread_ratio"], 320_000 / 160_000, places=12)
        self.assertAlmostEqual(metrics["p95_read_latency_spread_ratio"], 496_000 / 255_000, places=12)

        self.assertAlmostEqual(
            metrics["tail_amplification"]["dsp"]["read_p95_over_p50"],
            255_000 / 150_000,
            places=12,
        )
        self.assertAlmostEqual(
            metrics["tail_amplification"]["mcu"]["read_p95_over_p50"],
            496_000 / 248_000,
            places=12,
        )
        self.assertAlmostEqual(
            metrics["tail_amplification"]["mcu"]["read_p99_over_mean"],
            640_000 / 320_000,
            places=12,
        )

        self.assertAlmostEqual(metrics["rejection_share"]["dsp"], 20 / 200, places=12)
        self.assertAlmostEqual(metrics["rejection_share"]["npu"], 160 / 200, places=12)
        self.assertAlmostEqual(metrics["rejection_share"]["mcu"], 20 / 200, places=12)

        self.assertAlmostEqual(metrics["retry_intensity"]["dsp"], 20 / 200, places=12)
        self.assertAlmostEqual(metrics["retry_intensity"]["npu"], 160 / 4000, places=12)
        self.assertAlmostEqual(metrics["retry_intensity"]["mcu"], 20 / 100, places=12)

        # Must serialize cleanly under strict allow_nan=False
        serialized = json.dumps(metrics, allow_nan=False)
        self.assertIsInstance(json.loads(serialized), dict)

    def test_zero_division_and_nonfinite_edge_cases(self):
        summaries = {
            "idle_a": _make_summary(
                bandwidth_Bps=0.0,
                work_reads_completed=0,
                work_writes_completed=0,
                attempts=0,
                rejected_attempts=0,
                mean_read=0,
                p50_read=0,
                p95_read=0,
                p99_read=0,
            ),
            "idle_b": {
                "requests": {"attempts": 0, "rejected_attempts": 0},
                "payload": {"bandwidth_Bps": float("nan")},
                "latency_ticks": {
                    "mean_read": float("inf"),
                    "p50_read": 0,
                    "p95_read": 100,
                    "p99_read": float("nan"),
                },
            },
        }
        metrics = compute_fairness_metrics(summaries)
        self.assertEqual(metrics["initiator_count"], 2)
        self.assertIsNone(metrics["jains_bandwidth_index"])
        self.assertIsNone(metrics["jains_request_completion_index"])
        self.assertEqual(metrics["bandwidth_share"], {"idle_a": 0.0, "idle_b": 0.0})
        self.assertIsNone(metrics["read_latency_spread_ratio"])
        self.assertEqual(metrics["p95_read_latency_spread_ratio"], 1.0)
        self.assertEqual(
            metrics["tail_amplification"]["idle_a"],
            {
                "read_p95_over_p50": None,
                "read_p99_over_p50": None,
                "read_p99_over_mean": None,
            },
        )
        self.assertEqual(
            metrics["tail_amplification"]["idle_b"],
            {
                "read_p95_over_p50": None,
                "read_p99_over_p50": None,
                "read_p99_over_mean": None,
            },
        )
        self.assertEqual(metrics["rejection_share"], {"idle_a": 0.0, "idle_b": 0.0})
        self.assertEqual(metrics["retry_intensity"], {"idle_a": 0.0, "idle_b": 0.0})
        json.dumps(metrics, allow_nan=False)

    def test_empty_and_invalid_inputs_and_bandwidth_fallback(self):
        empty = compute_fairness_metrics({})
        self.assertEqual(empty["initiator_count"], 0)
        self.assertIsNone(empty["jains_bandwidth_index"])

        fallback = compute_fairness_metrics(
            {
                "a": _make_summary(bandwidth_Bps=None, bytes_read=1000, bytes_written=1000, elapsed_ticks=1000),
                "b": _make_summary(bandwidth_Bps=None, bytes_read=1000, bytes_written=1000, elapsed_ticks=1000),
            },
            tick_frequency_hz=1e9,
        )
        self.assertAlmostEqual(fallback["jains_bandwidth_index"], 1.0, places=12)

        with self.assertRaises(ValueError):
            compute_fairness_metrics(["not-a-dict"])
        with self.assertRaises(ValueError):
            compute_fairness_metrics({"dsp": _make_summary(bandwidth_Bps=-1.0)})


class DynamicSweepAxesAndHarnessTests(unittest.TestCase):
    def test_valid_sweep_parameters_and_values(self):
        valid_cases = [
            ("interconnect.width", 32),
            ("interconnect.link_delay", "5ns"),
            ("interconnect.link_bandwidth", "16GiB/s"),
            ("interconnect.req_queue_size", 4),
            ("interconnect.resp_queue_size", 4),
            ("memory", "ddr4"),
            ("workload.size", "default"),
            ("workload.size", "small"),
            ("workload.size", "medium"),
            ("workload.size", "large"),
            ("initiators.npu.max_outstanding", 32),
            ("initiators.dsp.max_outstanding", 4),
            ("initiators.custom_init_0.max_outstanding", 16),
            ("initiators.dsp.request_spacing", "1ns"),
            ("initiators.npu.request_spacing", "250ps"),
            ("initiators.dsp.compute_delay", "0ns"),
            ("initiators.dsp.compute_delay", "100ns"),
            ("initiators.dsp.idle_gap", "250ns"),
            ("initiators.mcu.idle_gap", "2.5us"),
            ("initiators.dsp.start_offset", "0ns"),
            ("initiators.npu_1.start_offset", "500ns"),
            ("initiators.npu.payload_seed", 0),
            ("initiators.mcu.payload_seed", 77),
            ("initiators.worker_9.payload_seed", 0xBEEF),
            ("initiators.dsp.num_blocks", 8),
            ("initiators.npu_2.num_blocks", 1),
        ]
        for param, val in valid_cases:
            with self.subTest(param=param, val=val):
                self.assertTrue(exp.is_valid_sweep_parameter(param))
                exp.validate_sweep_value(param, val)

    def test_invalid_sweep_parameters_and_values_rejected(self):
        bad_params = [
            "",
            None,
            42,
            "unknown.parameter",
            "interconnect.unknown",
            "workload.kernel",
            "initiators",
            "initiators.npu",
            "initiators..max_outstanding",
            "initiators.npu-0.max_outstanding",
            "initiators.npu.0.max_outstanding",
            "initiators.npu.unknown_field",
        ]
        for param in bad_params:
            with self.subTest(param=param):
                self.assertFalse(exp.is_valid_sweep_parameter(param))
                with self.assertRaises(ValueError):
                    exp.validate_sweep_value(param, 1)

        bad_values = [
            ("initiators.npu.max_outstanding", 0),
            ("initiators.npu.max_outstanding", -4),
            ("initiators.npu.max_outstanding", True),
            ("initiators.npu.max_outstanding", "8"),
            ("initiators.dsp.num_blocks", 0),
            ("initiators.dsp.num_blocks", -1),
            ("initiators.dsp.num_blocks", False),
            ("initiators.npu.payload_seed", -1),
            ("initiators.npu.payload_seed", True),
            ("initiators.npu.payload_seed", "0"),
            ("initiators.dsp.request_spacing", "5cycles"),
            ("initiators.dsp.request_spacing", "10"),
            ("initiators.dsp.request_spacing", 5),
            ("initiators.dsp.compute_delay", "10ticks"),
            ("initiators.dsp.idle_gap", "-1us"),
            ("initiators.dsp.start_offset", "100ghz"),
            ("initiators.dsp.start_offset", 0),
            ("interconnect.width", 0),
            ("interconnect.req_queue_size", 0),
            ("interconnect.resp_queue_size", 0),
            ("interconnect.link_delay", "5cycles"),
            ("interconnect.link_bandwidth", "16GB"),
            ("memory", "lpddr5"),
            ("workload.size", "huge"),
        ]
        for param, val in bad_values:
            with self.subTest(param=param, val=val):
                with self.assertRaises(ValueError):
                    exp.validate_sweep_value(param, val)

    def test_cli_dry_run_sweeps_for_offset_seed_and_idle_gap(self):
        manifest = REPO_ROOT / "experiments" / "cases" / "mixed-simple.json"
        out_dir = pathlib.Path(tempfile.gettempdir()) / "rapaf-eval-harness-dry-run"
        for param, values_json, expected_count in (
            ("initiators.dsp.start_offset", '["0ns","100ns","500ns"]', 3),
            ("initiators.npu.payload_seed", "[0,78,255]", 3),
            ("initiators.dsp.idle_gap", '["250ns","1us","4us"]', 3),
            ("initiators.mcu.num_blocks", "[2,4,8]", 3),
            ("workload.size", '["small","large"]', 3),
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(EXPERIMENTS_DIR / "experiments.py"),
                    "sweep",
                    "--manifest",
                    str(manifest),
                    "--parameter",
                    param,
                    "--values",
                    values_json,
                    "--output",
                    str(out_dir),
                    "--dry-run",
                ],
                cwd=REPO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{param} failed: {proc.stderr}")
            self.assertIn(f"{expected_count} unique simulations", proc.stdout)

    def test_plan_grid_concurrency_phase_fairness_study(self):
        suite_path = (
            REPO_ROOT / "experiments" / "cases" / "concurrency-phase-fairness-study.json"
        )
        points = exp.plan_grid(suite_path)
        self.assertEqual(len(points), 12)
        ots = set()
        gaps = set()
        for point in points:
            m = point["manifest"]
            self.assertEqual(m["architecture"], "chiplet_naive")
            self.assertEqual(m["connection"], "chiplet_naive")
            self.assertEqual(m["memory"], "ddr4")
            self.assertEqual(m["num_blocks"], 8)
            self.assertEqual(m["interconnect"]["link_bandwidth"], "16GiB/s")
            self.assertEqual(m["interconnect"]["link_delay"], "5ns")
            self.assertEqual(m["interconnect"]["req_queue_size"], 4)
            self.assertEqual(m["interconnect"]["resp_queue_size"], 4)
            ots.add(m["initiators"]["npu"]["max_outstanding"])
            gaps.add(m["initiators"]["dsp"]["idle_gap"])
        self.assertEqual(ots, {4, 16, 32, 64})
        self.assertEqual(gaps, {"250ns", "1us", "4us"})

    def test_configuration_id_invariance_on_existing_manifests_and_suites(self):
        cases = REPO_ROOT / "experiments" / "cases"
        simple_cid = exp.config_id(exp.resolved_inputs(exp.load(cases / "mixed-simple.json")))
        ddr4_cid = exp.config_id(exp.resolved_inputs(exp.load(cases / "mixed-ddr4.json")))
        self.assertEqual(simple_cid, "069b0e1cbde2a592")
        self.assertEqual(ddr4_cid, "9f0f4db17e1834f8")

        suite_a = exp.plan_grid(cases / "suite-a.json")
        self.assertEqual(len(suite_a), 15)
        self.assertEqual(
            [p["configuration_id"] for p in suite_a[:4]],
            ["92c3c7112d9705ff", "52c148acb9afad45", "bd4e4b861394204f", "31a883c529bb91a7"],
        )
        self.assertEqual(
            [p["configuration_id"] for p in suite_a[-2:]],
            ["4cea216d4e23180d", "8935d7885d6b8511"],
        )

        suite_b = exp.plan_grid(cases / "suite-b.json")
        self.assertEqual(len(suite_b), 96)
        self.assertEqual(
            [p["configuration_id"] for p in suite_b[:4]],
            ["06f90b8088c395e9", "92e008f1baaf548f", "633f633ee1ecd0f5", "697c00d6b6f0e874"],
        )
        self.assertEqual(
            [p["configuration_id"] for p in suite_b[-2:]],
            ["8e463a24136b80cb", "f9468335ca4a77da"],
        )

        suite_c = exp.plan_grid(cases / "chiplet-naive-grid-search.json")
        self.assertEqual(len(suite_c), 520)
        self.assertEqual(
            [p["configuration_id"] for p in suite_c[:2]],
            ["82c0706f50c39eff", "b9b8dc91a174c778"],
        )

    def test_run_one_stores_fairness_and_compare_remains_compatible(self):
        self.assertIn(HET_ARCH_DIR / "fairness.py", exp.SOURCE_FILES)
        with tempfile.TemporaryDirectory(dir=tempfile.gettempdir()) as tmp:
            tmp_path = pathlib.Path(tmp)
            fake_gem5 = tmp_path / "fake_gem5.sh"
            fake_gem5.write_text(
                "#!/bin/sh\n"
                "outdir=''\n"
                "for arg in \"$@\"; do\n"
                "  case \"$arg\" in --outdir=*) outdir=\"${arg#--outdir=}\" ;; esac\n"
                "done\n"
                "echo 'Global frequency set at 1000000000000 ticks per second'\n"
                "echo \"DSP prototype exit: cause='all agents completed', code=0\"\n"
                "python3 - \"$outdir\" <<'PY'\n"
                "import json, pathlib, sys\n"
                "out = pathlib.Path(sys.argv[1])\n"
                "for idx, (role, bw) in enumerate([('dsp', 1e9), ('npu', 1e9), ('mcu', 1e9)]):\n"
                "    (out / f'{role}_summary.json').write_text(json.dumps({\n"
                "        'verification_passed': 1,\n"
                "        'parameters': {'payload_seed': 10 + idx},\n"
                "        'requests': {\n"
                "            'attempts': 20, 'accepted': 16, 'completed': 16,\n"
                "            'rejected_attempts': 4,\n"
                "            'work_reads_completed': 8, 'work_writes_completed': 8,\n"
                "        },\n"
                "        'payload': {'bytes_read': 512, 'bytes_written': 512, 'bandwidth_Bps': bw},\n"
                "        'latency_ticks': {\n"
                "            'mean_read': 1000, 'max_read': 2000,\n"
                "            'mean_write': 1000, 'max_write': 2000,\n"
                "            'p50_read': 1000, 'p95_read': 1500, 'p99_read': 2000,\n"
                "            'p50_write': 1000, 'p95_write': 1500, 'p99_write': 2000,\n"
                "        },\n"
                "        'measurement': {'elapsed_ticks': 1024000},\n"
                "    }), encoding='utf-8')\n"
                "(out / 'memory_metrics.json').write_text(json.dumps({'memory_systems': {}}), encoding='utf-8')\n"
                "PY\n",
                encoding="utf-8",
            )
            os.chmod(fake_gem5, os.stat(fake_gem5).st_mode | stat.S_IXUSR)

            manifest = exp.load(REPO_ROOT / "experiments" / "cases" / "mixed-simple.json")
            out_dir = tmp_path / "run-out"
            fake_identity = {
                "source_revision": "test-rev",
                "gem5_revision": "f5c5a6e",
                "source_code_sha256": exp.source_identity(),
                "gem5_binary_sha256": "fake-sha256",
            }
            result = exp.run_one(
                manifest, fake_gem5, out_dir, timeout=15, identity=fake_identity
            )
            self.assertTrue(result["simulation_passed"])
            self.assertIn("fairness", result)
            self.assertEqual(result["fairness"]["initiator_count"], 3)
            self.assertAlmostEqual(result["fairness"]["jains_bandwidth_index"], 1.0, places=12)

            saved = exp.load(out_dir / "results.json")
            self.assertEqual(saved["fairness"], result["fairness"])

            legacy_reference = dict(saved)
            legacy_reference.pop("fairness", None)
            diff = exp.compare(legacy_reference, saved)
            self.assertTrue(diff["passed"], msg=str(diff))
            self.assertEqual(diff["comparison_errors"], [])


if __name__ == "__main__":
    unittest.main()
