#!/usr/bin/env python3
"""Unit tests for configurable best-effort, soft, and hard QoS contracts."""

import json
import os
import pathlib
import stat
import sys
import tempfile
import textwrap
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "experiments"))
sys.path.insert(0, str(REPO_ROOT / "src" / "experiments" / "heterogeneous_architecture"))

import experiments as exp
from qos_contracts import QOS_METRICS, evaluate_qos_contracts, validate_qos_contracts


TICK_HZ = 1_000_000_000_000  # 1 THz -> 1 tick = 1 ps, 1000 ticks = 1 ns


def _make_summary(
    *,
    p50_read_ns=30.0,
    p95_read_ns=33.0,
    p99_read_ns=35.0,
    mean_read_ns=31.0,
    max_read_ns=40.0,
    mean_write_ns=28.0,
    p95_write_ns=32.0,
    p99_write_ns=34.0,
    max_write_ns=38.0,
    block_ns=(1200.0, 1250.0, 1220.0, 1240.0),
    elapsed_us=10.0,
    bandwidth_gbps=1.2,
    traffic_class=None,
):
    block_ticks = [int(round(val * 1000.0)) for val in block_ns]
    summary = {
        "verification_passed": 1,
        "parameters": {"payload_seed": 42, "max_outstanding": 8},
        "requests": {
            "accepted": 32,
            "completed": 32,
            "work_reads_completed": 16,
            "work_writes_completed": 16,
        },
        "payload": {
            "bytes_read": 1024,
            "bytes_written": 1024,
            "bandwidth_Bps": bandwidth_gbps * 1e9,
        },
        "latency_ticks": {
            "mean_read": int(round(mean_read_ns * 1000.0)),
            "p50_read": int(round(p50_read_ns * 1000.0)),
            "p95_read": int(round(p95_read_ns * 1000.0)),
            "p99_read": int(round(p99_read_ns * 1000.0)),
            "max_read": int(round(max_read_ns * 1000.0)),
            "mean_write": int(round(mean_write_ns * 1000.0)),
            "p50_write": int(round(mean_write_ns * 1000.0)),
            "p95_write": int(round(p95_write_ns * 1000.0)),
            "p99_write": int(round(p99_write_ns * 1000.0)),
            "max_write": int(round(max_write_ns * 1000.0)),
        },
        "measurement": {
            "elapsed_ticks": int(round(elapsed_us * 1_000_000.0)),
            "mean_block_ticks": int(round(sum(block_ticks) / len(block_ticks))),
            "max_block_ticks": max(block_ticks),
            "block_ticks": block_ticks,
        },
    }
    if traffic_class is not None:
        summary["traffic_class"] = traffic_class
    return summary


def _write_fake_gem5(directory):
    """Create a deterministic fake gem5 script driven by NPU max_outstanding."""
    script = directory / "fake_gem5.py"
    script.write_text(
        textwrap.dedent(
            """\
            #!/usr/bin/env python3
            import json
            import pathlib
            import sys

            outdir = None
            config_path = None
            for arg in sys.argv[1:]:
                if arg.startswith("--outdir="):
                    outdir = pathlib.Path(arg.split("=", 1)[1])
                elif arg.startswith("--config="):
                    config_path = pathlib.Path(arg.split("=", 1)[1])

            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            npu_ot = cfg.get("initiators", {}).get("npu", {}).get("max_outstanding", 8)
            if npu_ot <= 8:
                dsp_p95, mcu_p95, npu_bw = 170.0, 185.0, 5.4
            elif npu_ot <= 32:
                dsp_p95, mcu_p95, npu_bw = 235.0, 290.0, 8.6
            else:
                dsp_p95, mcu_p95, npu_bw = 390.0, 510.0, 9.1

            def make_role(p95_ns, bw_gbps, seed):
                p95_ticks = int(round(p95_ns * 1000))
                return {
                    "verification_passed": 1,
                    "parameters": {"payload_seed": seed, "max_outstanding": npu_ot},
                    "requests": {
                        "accepted": 16,
                        "completed": 16,
                        "work_reads_completed": 8,
                        "work_writes_completed": 8,
                    },
                    "payload": {
                        "bytes_read": 512,
                        "bytes_written": 512,
                        "bandwidth_Bps": bw_gbps * 1e9,
                    },
                    "latency_ticks": {
                        "mean_read": p95_ticks - 15000,
                        "p50_read": p95_ticks - 20000,
                        "p95_read": p95_ticks,
                        "p99_read": p95_ticks + 10000,
                        "max_read": p95_ticks + 20000,
                        "mean_write": p95_ticks - 10000,
                        "p50_write": p95_ticks - 15000,
                        "p95_write": p95_ticks,
                        "p99_write": p95_ticks + 5000,
                        "max_write": p95_ticks + 15000,
                    },
                    "measurement": {
                        "elapsed_ticks": 50_000_000,
                        "mean_block_ticks": p95_ticks * 8,
                        "max_block_ticks": p95_ticks * 9,
                        "block_ticks": [p95_ticks * 8, p95_ticks * 9],
                    },
                }

            (outdir / "dsp_summary.json").write_text(
                json.dumps(make_role(dsp_p95, 0.8, 213)), encoding="utf-8"
            )
            (outdir / "npu_summary.json").write_text(
                json.dumps(make_role(240.0, npu_bw, 78)), encoding="utf-8"
            )
            (outdir / "mcu_summary.json").write_text(
                json.dumps(make_role(mcu_p95, 0.05, 77)), encoding="utf-8"
            )
            (outdir / "run_counter.txt").write_text(str(npu_ot), encoding="utf-8")
            print("Global frequency set at 1000000000000 ticks per second")
            print("DSP prototype exit: cause=DSP prototype completed")
            """
        ),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


class QoSContractsValidationTests(unittest.TestCase):
    def test_default_operator_and_normalization(self):
        contracts = validate_qos_contracts([
            {
                "name": "mcu_tail",
                "target": "mcu",
                "mode": "hard",
                "metric": "p95_read_latency_ns",
                "threshold": 350,
            },
            {
                "name": "npu_bw",
                "target": "npu",
                "mode": "best_effort",
                "metric": "bandwidth_GBps",
                "threshold": 7.5,
            },
        ])
        self.assertEqual(contracts[0]["op"], "<=")
        self.assertEqual(contracts[0]["threshold"], 350.0)
        self.assertEqual(contracts[0]["max_violation_rate"], 0.0)
        self.assertEqual(contracts[1]["op"], ">=")
        self.assertEqual(contracts[1]["threshold"], 7.5)

    def test_all_supported_metrics_accepted(self):
        for idx, metric in enumerate(QOS_METRICS):
            validated = validate_qos_contracts([
                {
                    "name": f"c_{idx}",
                    "target": "dsp",
                    "mode": "soft",
                    "metric": metric,
                    "threshold": 10.0,
                }
            ])
            self.assertEqual(validated[0]["metric"], metric)

    def test_invalid_schemas_raise_value_error(self):
        base = {
            "name": "valid_name",
            "target": "mcu",
            "mode": "soft",
            "metric": "p95_read_latency_ns",
            "op": "<=",
            "threshold": 350.0,
            "max_violation_rate": 0.1,
        }
        invalid_payloads = [
            None,
            {},
            [],
            ["not-a-dict"],
            [{**base, "unknown_key": 1}],
            [{**base, "name": ""}],
            [{**base, "name": "   "}],
            [base, {**base}],  # duplicate contract name
            [{**base, "target": ""}],
            [{**base, "target": "class:"}],
            [{**base, "target": "class:   "}],
            [{**base, "mode": "critical"}],
            [{**base, "metric": "ipc"}],
            [{**base, "op": "=="}],
            [{**base, "threshold": 0}],
            [{**base, "threshold": -5.0}],
            [{**base, "threshold": True}],
            [{**base, "threshold": float("nan")}],
            [{**base, "threshold": float("inf")}],
            [{**base, "max_violation_rate": -0.01}],
            [{**base, "max_violation_rate": 1.01}],
            [{**base, "max_violation_rate": False}],
            [{**base, "mode": "hard", "max_violation_rate": 0.05}],
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    validate_qos_contracts(payload)


class QoSContractsEvaluationTests(unittest.TestCase):
    def test_simple_memory_baseline_compliance(self):
        # Empirical SimpleMemory baseline: DSP & MCU p95 read latency = 33 ns
        summaries = {
            "dsp": _make_summary(p95_read_ns=33.0, bandwidth_gbps=1.4),
            "npu": _make_summary(p95_read_ns=36.0, bandwidth_gbps=6.2),
            "mcu": _make_summary(p95_read_ns=33.0, bandwidth_gbps=0.05),
        }
        contracts = [
            {
                "name": "mcu_hard_40ns",
                "target": "mcu",
                "mode": "hard",
                "metric": "p95_read_latency_ns",
                "threshold": 40.0,
            },
            {
                "name": "dsp_soft_35ns",
                "target": "dsp",
                "mode": "soft",
                "metric": "p95_read_latency_ns",
                "threshold": 35.0,
            },
            {
                "name": "npu_best_effort_8gbps",
                "target": "npu",
                "mode": "best_effort",
                "metric": "bandwidth_GBps",
                "threshold": 8.0,
            },
        ]
        report = evaluate_qos_contracts(contracts, summaries, TICK_HZ)
        self.assertEqual(report["contracts_evaluated"], 3)
        self.assertTrue(report["qos_passed"])
        self.assertFalse(report["hard_failed"])
        self.assertFalse(report["soft_failed"])
        self.assertEqual(report["hard_failure_count"], 0)
        self.assertEqual(report["soft_failure_count"], 0)
        self.assertEqual(report["best_effort_miss_count"], 1)

        by_name = {entry["name"]: entry for entry in report["results"]}
        self.assertAlmostEqual(by_name["mcu_hard_40ns"]["worst_margin"], 7.0)
        self.assertEqual(by_name["mcu_hard_40ns"]["status"], "passed")
        self.assertAlmostEqual(by_name["npu_best_effort_8gbps"]["worst_margin"], -1.8)
        self.assertEqual(by_name["npu_best_effort_8gbps"]["status"], "best_effort_missed")

    def test_soft_block_latency_samples_within_and_exceeding_max_violation_rate(self):
        # 10 blocks: 2 blocks exceed 220 ns (230 ns, 250 ns) -> violation_rate = 0.20
        block_samples_ns = [180.0, 195.0, 210.0, 230.0, 200.0, 215.0, 250.0, 190.0, 205.0, 220.0]
        summaries = {
            "dsp": _make_summary(block_ns=block_samples_ns),
        }

        within_contract = [
            {
                "name": "dsp_block_soft_20pct",
                "target": "dsp",
                "mode": "soft",
                "metric": "block_latency_ns",
                "op": "<=",
                "threshold": 220.0,
                "max_violation_rate": 0.20,
            }
        ]
        within_report = evaluate_qos_contracts(within_contract, summaries, TICK_HZ)
        self.assertTrue(within_report["qos_passed"])
        self.assertFalse(within_report["soft_failed"])
        self.assertEqual(within_report["soft_failure_count"], 0)
        rec = within_report["results"][0]
        self.assertEqual(rec["sample_count"], 10)
        self.assertEqual(rec["violation_count"], 2)
        self.assertAlmostEqual(rec["violation_rate"], 0.20)
        self.assertAlmostEqual(rec["observed_max"], 250.0)
        self.assertAlmostEqual(rec["worst_margin"], -30.0)
        self.assertTrue(rec["passed"])

        exceeding_contract = [
            {
                "name": "dsp_block_soft_10pct",
                "target": "dsp",
                "mode": "soft",
                "metric": "block_latency_ns",
                "op": "<=",
                "threshold": 220.0,
                "max_violation_rate": 0.10,
            }
        ]
        exceed_report = evaluate_qos_contracts(exceeding_contract, summaries, TICK_HZ)
        # Soft contract failure sets soft_failed=True while keeping qos_passed=True (no hard failure)
        self.assertTrue(exceed_report["qos_passed"])
        self.assertFalse(exceed_report["hard_failed"])
        self.assertTrue(exceed_report["soft_failed"])
        self.assertEqual(exceed_report["soft_failure_count"], 1)
        self.assertEqual(exceed_report["results"][0]["status"], "soft_failed")

    def test_hard_contract_failure_marks_qos_failed(self):
        # Empirical Suite B/C OT=128 spike: DSP p95 = 390 ns, MCU p95 = 520 ns, NPU = 9.1 GB/s
        summaries = {
            "dsp": _make_summary(p95_read_ns=390.0),
            "npu": _make_summary(p95_read_ns=280.0, bandwidth_gbps=9.1),
            "mcu": _make_summary(p95_read_ns=520.0),
        }
        contracts = [
            {
                "name": "mcu_p95_hard",
                "target": "mcu",
                "mode": "hard",
                "metric": "p95_read_latency_ns",
                "threshold": 350.0,
            },
            {
                "name": "dsp_p95_soft",
                "target": "dsp",
                "mode": "soft",
                "metric": "p95_read_latency_ns",
                "threshold": 220.0,
            },
            {
                "name": "npu_bw_be",
                "target": "npu",
                "mode": "best_effort",
                "metric": "bandwidth_GBps",
                "threshold": 7.5,
            },
        ]
        report = evaluate_qos_contracts(contracts, summaries, TICK_HZ)
        self.assertFalse(report["qos_passed"])
        self.assertTrue(report["hard_failed"])
        self.assertTrue(report["soft_failed"])
        self.assertEqual(report["hard_failure_count"], 1)
        self.assertEqual(report["soft_failure_count"], 1)
        self.assertEqual(report["best_effort_miss_count"], 0)
        mcu_entry = next(r for r in report["results"] if r["name"] == "mcu_p95_hard")
        self.assertAlmostEqual(mcu_entry["worst_margin"], -170.0)
        self.assertEqual(mcu_entry["status"], "hard_failed")

    def test_traffic_class_and_wildcard_and_custom_initiator_targeting(self):
        summaries = {
            "dsp_0": _make_summary(p95_read_ns=180.0, traffic_class="realtime"),
            "dsp_1": _make_summary(p95_read_ns=210.0),
            "mcu_ctrl": _make_summary(p95_read_ns=150.0, elapsed_us=24.0),
        }
        manifest_initiators = {
            "dsp_1": {"traffic_class": "realtime"},
            "mcu_ctrl": {"traffic_class": "control"},
        }
        contracts = [
            {
                "name": "rt_class_soft",
                "target": "class:realtime",
                "mode": "soft",
                "metric": "p95_read_latency_ns",
                "threshold": 200.0,
            },
            {
                "name": "ctrl_completion_hard",
                "target": "class:control",
                "mode": "hard",
                "metric": "completion_time_us",
                "op": "<",
                "threshold": 25.0,
            },
            {
                "name": "all_max_read",
                "target": "*",
                "mode": "best_effort",
                "metric": "max_read_latency_ns",
                "op": "<=",
                "threshold": 500.0,
            },
        ]
        report = evaluate_qos_contracts(
            contracts, summaries, TICK_HZ, manifest_initiators=manifest_initiators
        )
        # 2 realtime + 1 control + 3 wildcard = 6 evaluation records
        self.assertEqual(report["contracts_evaluated"], 6)
        self.assertTrue(report["qos_passed"])
        self.assertTrue(report["soft_failed"])
        self.assertEqual(report["soft_failure_count"], 1)
        rt_initiators = [
            r["initiator"] for r in report["results"] if r["name"] == "rt_class_soft"
        ]
        self.assertEqual(rt_initiators, ["dsp_0", "dsp_1"])

        with self.assertRaises(ValueError):
            evaluate_qos_contracts(
                [
                    {
                        "name": "missing_class",
                        "target": "class:nonexistent",
                        "mode": "hard",
                        "metric": "p95_read_latency_ns",
                        "threshold": 100.0,
                    }
                ],
                summaries,
                TICK_HZ,
                manifest_initiators=manifest_initiators,
            )


class ExperimentsIntegrationTests(unittest.TestCase):
    def test_existing_manifests_configuration_id_invariance(self):
        simple_path = REPO_ROOT / "experiments" / "cases" / "mixed-simple.json"
        ddr4_path = REPO_ROOT / "experiments" / "cases" / "mixed-ddr4.json"
        chiplet_path = REPO_ROOT / "experiments" / "cases" / "chiplet-naive-setting.json"

        simple_resolved = exp.resolved_inputs(exp.load(simple_path))
        ddr4_resolved = exp.resolved_inputs(exp.load(ddr4_path))
        chiplet_resolved = exp.resolved_inputs(exp.load(chiplet_path))

        self.assertNotIn("qos_contracts", simple_resolved)
        self.assertNotIn("qos_contracts", ddr4_resolved)
        self.assertNotIn("qos_contracts", chiplet_resolved)

        self.assertEqual(exp.config_id(simple_resolved), "069b0e1cbde2a592")
        self.assertEqual(exp.config_id(ddr4_resolved), "9f0f4db17e1834f8")
        self.assertEqual(exp.config_id(chiplet_resolved), "5ab6417a61b56d24")

        # Empty/None qos_contracts are omitted cleanly so configuration_id stays identical
        with_empty = dict(exp.load(simple_path), qos_contracts=[])
        self.assertEqual(exp.config_id(exp.resolved_inputs(with_empty)), "069b0e1cbde2a592")

        # Non-empty qos_contracts are normalized and hashed into configuration_id
        with_contract = dict(
            exp.load(simple_path),
            qos_contracts=[
                {
                    "name": "mcu_p95",
                    "target": "mcu",
                    "mode": "hard",
                    "metric": "p95_read_latency_ns",
                    "threshold": 40.0,
                }
            ],
        )
        resolved_with_contract = exp.resolved_inputs(with_contract)
        self.assertIn("qos_contracts", resolved_with_contract)
        self.assertNotEqual(exp.config_id(resolved_with_contract), "069b0e1cbde2a592")

    def test_plan_grid_on_qos_contracts_study_manifest(self):
        suite_path = REPO_ROOT / "experiments" / "cases" / "qos-contracts-study.json"
        points = exp.plan_grid(suite_path)
        self.assertEqual(len(points), 3)
        ots = [p["manifest"]["initiators"]["npu"]["max_outstanding"] for p in points]
        self.assertEqual(ots, [8, 32, 128])
        for point in points:
            manifest = point["manifest"]
            self.assertEqual(manifest["architecture"], "chiplet_naive")
            self.assertEqual(manifest["memory"], "ddr4")
            self.assertEqual(manifest["interconnect"]["link_bandwidth"], "16GiB/s")
            self.assertEqual(manifest["interconnect"]["req_queue_size"], 4)
            self.assertEqual(manifest["interconnect"]["resp_queue_size"], 4)
            self.assertEqual(len(manifest["qos_contracts"]), 3)
            # Ensure plan_grid configuration_id equals run_one's resolved_inputs configuration_id
            self.assertEqual(
                exp.config_id(exp.resolved_inputs(manifest)),
                point["configuration_id"],
            )

    def test_run_grid_and_sweep_and_resume_stop_on_hard_qos(self):
        suite_path = REPO_ROOT / "experiments" / "cases" / "qos-contracts-study.json"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = pathlib.Path(tmp)
            fake_gem5 = _write_fake_gem5(tmp_root)

            # Put hard-failing OT=128 first in a temporary suite to test early stopping
            early_suite_data = exp.load(suite_path)
            early_suite_data["manifest"] = str(
                (REPO_ROOT / "experiments" / "cases" / early_suite_data["manifest"]).resolve()
            )
            early_suite_data["axes"]["initiators.npu.max_outstanding"] = [128, 32, 8]
            early_suite = tmp_root / "early-qos-suite.json"
            early_suite.write_text(json.dumps(early_suite_data, indent=2), encoding="utf-8")

            # 1) Default run_grid finishes all 3 points and returns 1 due to hard QoS failure at OT=128
            full_grid_out = tmp_root / "grid-full"
            rc_full = exp.run_grid(early_suite, fake_gem5, full_grid_out, 30.0, stop_on_hard_qos=False)
            self.assertEqual(rc_full, 1)
            full_summary = exp.load(full_grid_out / "grid_summary.json")
            self.assertEqual(full_summary["evaluated_points"], 3)
            self.assertEqual(full_summary["simulation_passed_count"], 3)
            self.assertEqual(full_summary["hard_qos_failures"], 1)
            self.assertFalse(full_summary["stopped_on_hard_qos"])

            # Verify run_one kept simulation_passed=True while setting qos_passed=False on OT=128
            results = [exp.load(p) for p in (full_grid_out / "runs").rglob("results.json")]
            ot128_res = next(
                r for r in results
                if r["configuration"]["initiators"]["npu"]["max_outstanding"] == 128
            )
            self.assertTrue(ot128_res["simulation_passed"])
            self.assertFalse(ot128_res["qos_passed"])
            self.assertTrue(ot128_res["qos"]["hard_failed"])

            # 2) stop_on_hard_qos=True stops immediately after OT=128 (1 point evaluated out of 3)
            stop_grid_out = tmp_root / "grid-stop"
            rc_stop = exp.run_grid(early_suite, fake_gem5, stop_grid_out, 30.0, stop_on_hard_qos=True)
            self.assertEqual(rc_stop, 1)
            stop_summary = exp.load(stop_grid_out / "grid_summary.json")
            self.assertEqual(stop_summary["evaluated_points"], 1)
            self.assertEqual(stop_summary["hard_qos_failures"], 1)
            self.assertTrue(stop_summary["stopped_on_hard_qos"])

            # 3) 1D sweep with stop_on_hard_qos=True stops on first hard-failing point
            points = exp.plan_grid(early_suite)
            base_manifest = points[0]["manifest"]  # OT=128 nominal
            sweep_stop_out = tmp_root / "sweep-stop"
            rc_sweep = exp.run_sweep(
                base_manifest,
                fake_gem5,
                sweep_stop_out,
                "initiators.npu.max_outstanding",
                [128, 32, 8],
                30.0,
                stop_on_hard_qos=True,
            )
            self.assertEqual(rc_sweep, 1)
            sweep_json = exp.load(sweep_stop_out / "sweep.json")
            self.assertEqual(len(sweep_json["results"]), 1)
            self.assertEqual(sweep_json["hard_qos_failures"], 1)
            self.assertTrue(sweep_json["stopped_on_hard_qos"])

            # 4) resume with stop_on_hard_qos=True refuses to launch subsequent manifest into a failed root
            ot32_manifest = points[1]["manifest"]
            rc_resume = exp.run_resume(
                ot32_manifest, fake_gem5, stop_grid_out, 30.0, stop_on_hard_qos=True
            )
            self.assertEqual(rc_resume, 1)


if __name__ == "__main__":
    unittest.main()
