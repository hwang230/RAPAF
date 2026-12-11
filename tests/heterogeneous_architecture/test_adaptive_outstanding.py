#!/usr/bin/env python3
"""Unit tests for Module 4: Adaptive Outstanding-Request Limits."""

import importlib
import json
import pathlib
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[2]
HETERO_DIR = ROOT / "src" / "experiments" / "heterogeneous_architecture"
EXPERIMENTS_DIR = ROOT / "src" / "experiments"
for entry in (str(HETERO_DIR), str(EXPERIMENTS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import experiment_config  # noqa: E402
import experiments  # noqa: E402
from workloads import (  # noqa: E402
    ADAPT_MODES,
    ADAPT_SIGNALS,
    ROLES,
    build_convolution_profile,
    build_gemm_profile,
    normalize_adaptive_overrides,
    profile_for_role,
    resolve_profiles,
)


class _DummyArgs:
    def __init__(self):
        self.config = "inline.json"
        self.memory = "ddr4"
        self.connection = "chiplet_naive"
        self.mem_size = "16MiB"
        self.simple_latency = "30ns"
        self.simple_bandwidth = "12.8GiB/s"
        self.sys_clock = "1GHz"
        self.request_size = 64
        self.reads_per_block = 8
        self.writes_per_block = 8
        self.request_spacing = "1ns"
        self.compute_delay = "100ns"
        self.idle_gap = "1us"
        self.max_outstanding = 1
        self.num_blocks = 20
        self.input_base = 0x1000
        self.output_base = 0x8000
        self.cache_line_size = 64
        self.timeout = "10ms"
        self.summary = "dsp_summary.json"
        self.metrics_json = "memory_metrics.json"
        self.metrics_csv = "memory_metrics.csv"
        self.workload = "synthetic"
        self.workload_type = "synthetic"
        self.workload_size = "default"
        self.kernel = None
        self.configuration = "config_a"
        self.agents = None
        self.initiator_configs = {}
        self.interconnect_options = {}
        self.config_manifest = {}


def _load_run_dsp_with_stub_m5():
    """Import run_dsp.py with a lightweight stdlib stub for gem5's m5 module."""
    m5_mod = types.ModuleType("m5")
    m5_mod.options = types.SimpleNamespace(outdir=tempfile.gettempdir())

    class _FakeSimObject:
        def __init__(self, *args, **kwargs):
            self._args = args
            self._kwargs = dict(kwargs)
            for key, val in kwargs.items():
                setattr(self, key, val)
            if not hasattr(self, "cpu_side_ports"):
                self.cpu_side_ports = object()
            if not hasattr(self, "mem_side_ports"):
                self.mem_side_ports = object()
            if not hasattr(self, "cpu_side_port"):
                self.cpu_side_port = object()
            if not hasattr(self, "mem_side_port"):
                self.mem_side_port = object()
            if not hasattr(self, "port"):
                self.port = object()

    objects_mod = types.ModuleType("m5.objects")
    for cls_name in (
        "AddrRange",
        "ChipletLink",
        "CommMonitor",
        "DDR3_1600_8x8",
        "DDR4_2400_8x8",
        "DDR5_4400_4x8",
        "DspInitiator",
        "HBMCtrl",
        "HBM_2000_4H_1x64",
        "McuInitiator",
        "MemCtrl",
        "NoncoherentXBar",
        "NpuInitiator",
        "Root",
        "SimpleMemory",
        "SrcClockDomain",
        "System",
        "TrafficRunCoordinator",
        "VoltageDomain",
    ):
        setattr(objects_mod, cls_name, type(cls_name, (_FakeSimObject,), {}))

    util_mod = types.ModuleType("m5.util")
    convert_mod = types.ModuleType("m5.util.convert")

    def _to_memory_size(text):
        raw = str(text).strip()
        units = {
            "GiB": 1024**3,
            "MiB": 1024**2,
            "KiB": 1024,
            "GB": 1000**3,
            "MB": 1000**2,
            "KB": 1000,
            "B": 1,
        }
        for suffix, scale in units.items():
            if raw.endswith(suffix):
                return int(float(raw[: -len(suffix)]) * scale)
        return int(raw, 0)

    convert_mod.toMemorySize = _to_memory_size
    util_mod.convert = convert_mod
    m5_mod.objects = objects_mod
    m5_mod.util = util_mod

    patched = {
        "m5": m5_mod,
        "m5.objects": objects_mod,
        "m5.util": util_mod,
        "m5.util.convert": convert_mod,
    }
    for mod_name in ("interconnects", "memory_targets", "run_dsp"):
        sys.modules.pop(mod_name, None)
    with mock.patch.dict(sys.modules, patched):
        interconnects_mod = importlib.import_module("interconnects")
        memory_targets_mod = importlib.import_module("memory_targets")
        run_dsp_mod = importlib.import_module("run_dsp")
        return run_dsp_mod, interconnects_mod, memory_targets_mod, patched


class TestAdaptiveConfigNormalization(unittest.TestCase):
    def test_defaults_preserve_non_adaptive_behavior(self):
        profiles = resolve_profiles("synthetic")
        for role in ROLES:
            p = profiles[role]
            self.assertEqual(p.start_offset, "0ns")
            self.assertEqual(p.traffic_class, "best_effort")
            self.assertFalse(p.latency_sensitive)
            self.assertEqual(p.adapt_mode, "none")
            self.assertEqual(p.adapt_signal, "combined")
            self.assertEqual(p.min_outstanding, 1)
            self.assertEqual(p.adapt_interval, "1us")
            self.assertAlmostEqual(p.adapt_high_threshold, 0.25)
            self.assertAlmostEqual(p.adapt_low_threshold, 0.05)
            self.assertEqual(p.adapt_step_up, 1)
            self.assertEqual(p.adapt_step_down, 2)
            self.assertAlmostEqual(p.adapt_decrease_factor, 0.5)

    def test_nested_adaptive_dict_matches_flat_overrides(self):
        flat_npu = {
            "max_outstanding": 64,
            "min_outstanding": 4,
            "start_offset": "250ns",
            "traffic_class": "bulk_ai",
            "latency_sensitive": False,
            "adapt_mode": "aimd",
            "adapt_signal": "peer_latency",
            "adapt_interval": "2us",
            "adapt_high_threshold": 0.40,
            "adapt_low_threshold": 0.10,
            "adapt_step_up": 2,
            "adapt_step_down": 3,
            "adapt_decrease_factor": 0.5,
        }
        nested_npu = {
            "max_outstanding": 64,
            "start_offset": "250ns",
            "traffic_class": "bulk_ai",
            "adaptive": {
                "mode": "aimd",
                "signal": "peer_latency",
                "min_outstanding": 4,
                "interval": "2us",
                "high_threshold": 0.40,
                "low_threshold": 0.10,
                "step_up": 2,
                "step_down": 3,
                "decrease_factor": 0.5,
            },
        }
        for workload, kernel, preset in (
            ("synthetic", None, None),
            ("ai_kernel", "convolution", "large"),
            ("ai_kernel", "gemm", "medium"),
            ("ai_kernel", "attention", None),
        ):
            p_flat = resolve_profiles(
                workload, kernel, {"npu": flat_npu}, preset=preset
            )["npu"]
            p_nested = resolve_profiles(
                workload, kernel, {"npu": nested_npu}, preset=preset
            )["npu"]
            self.assertEqual(p_flat, p_nested)
            self.assertEqual(p_flat.adapt_mode, "aimd")
            self.assertEqual(p_flat.min_outstanding, 4)
            self.assertEqual(p_flat.max_outstanding, 64)
            self.assertEqual(p_flat.start_offset, "250ns")

    def test_builders_accept_nested_and_flat_adaptive_fields(self):
        conv = build_convolution_profile(
            preset="large",
            adaptive={
                "mode": "hysteresis",
                "signal": "link_occupancy",
                "min_outstanding": 4,
                "max_outstanding": 64,
                "step_down": 4,
            },
        )
        self.assertEqual(conv.adapt_mode, "hysteresis")
        self.assertEqual(conv.adapt_signal, "link_occupancy")
        self.assertEqual(conv.min_outstanding, 4)
        self.assertEqual(conv.max_outstanding, 64)
        self.assertEqual(conv.adapt_step_down, 4)

        gemm = build_gemm_profile(
            preset="medium",
            max_outstanding=32,
            min_outstanding=2,
            adapt_mode="aimd",
            adapt_decrease_factor=0.75,
        )
        self.assertEqual(gemm.adapt_mode, "aimd")
        self.assertEqual(gemm.min_outstanding, 2)
        self.assertEqual(gemm.max_outstanding, 32)
        self.assertAlmostEqual(gemm.adapt_decrease_factor, 0.75)

    def test_manifest_resolution_preserves_adaptive_fields(self):
        manifest = {
            "architecture": "chiplet_naive",
            "connection": "chiplet_naive",
            "memory": "ddr4",
            "workload": {"type": "ai_kernel", "kernel": "convolution", "size": "large"},
            "initiators": {
                "dsp": {"latency_sensitive": True, "traffic_class": "realtime"},
                "mcu": {"latency_sensitive": True, "start_offset": "50ns"},
                "npu": {
                    "max_outstanding": 64,
                    "adaptive": {
                        "mode": "aimd",
                        "signal": "combined",
                        "min_outstanding": 4,
                    },
                },
            },
        }
        args = _DummyArgs()
        experiment_config.apply_manifest(args, manifest)
        profiles = resolve_profiles(
            args.workload_type,
            args.kernel,
            args.initiator_configs,
            preset=args.workload_size,
        )
        resolved = experiment_config.resolved_manifest(args, profiles)
        self.assertTrue(resolved["initiators"]["dsp"]["latency_sensitive"])
        self.assertEqual(resolved["initiators"]["dsp"]["traffic_class"], "realtime")
        self.assertEqual(resolved["initiators"]["mcu"]["start_offset"], "50ns")
        self.assertEqual(resolved["initiators"]["npu"]["adapt_mode"], "aimd")
        self.assertEqual(resolved["initiators"]["npu"]["min_outstanding"], 4)
        self.assertEqual(resolved["initiators"]["npu"]["max_outstanding"], 64)


class TestAdaptiveValidationAndWiring(unittest.TestCase):
    def test_all_modes_and_signals_accepted(self):
        for mode in ADAPT_MODES:
            for signal in ADAPT_SIGNALS:
                p = profile_for_role(
                    "npu",
                    max_outstanding=16,
                    min_outstanding=2,
                    adapt_mode=mode,
                    adapt_signal=signal,
                )
                self.assertEqual(p.adapt_mode, mode)
                self.assertEqual(p.adapt_signal, signal)

    def test_invalid_parameters_rejected(self):
        bad_overrides = [
            {"adapt_mode": "cubic"},
            {"adapt_mode": 123},
            {"adapt_signal": "ecn"},
            {"min_outstanding": 0},
            {"min_outstanding": -1},
            {"min_outstanding": True},
            {"max_outstanding": 8, "min_outstanding": 16},
            {"adapt_mode": "aimd", "adapt_interval": "0ns"},
            {"adapt_interval": "100cycles"},
            {"start_offset": "-5ns"},
            {"start_offset": 100},
            {"adapt_low_threshold": -0.01},
            {"adapt_low_threshold": 0.5, "adapt_high_threshold": 0.25},
            {"adapt_step_up": 0},
            {"adapt_step_down": 0},
            {"adapt_decrease_factor": 0.0},
            {"adapt_decrease_factor": 1.0},
            {"adapt_decrease_factor": 1.25},
            {"adapt_decrease_factor": float("nan")},
            {"latency_sensitive": "true"},
            {"traffic_class": ""},
            {"adaptive": "aimd"},
            {"adaptive": {"unknown_knob": 1}},
            {"adapt_mode": "aimd", "adaptive": {"mode": "hysteresis"}},
            {"adaptive": {"mode": "aimd", "adapt_mode": "hysteresis"}},
        ]
        for bad in bad_overrides:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    profile_for_role("npu", **bad)
                if not any(
                    isinstance(v, float) and v != v for v in bad.values()
                ):
                    with self.assertRaises(ValueError):
                        experiments.resolved_inputs(
                            {
                                "architecture": "chiplet_naive",
                                "connection": "chiplet_naive",
                                "initiators": {"npu": bad},
                            }
                        )

        with self.assertRaises(ValueError):
            normalize_adaptive_overrides(
                {"min_outstanding": 4, "adaptive": {"min_outstanding": 8}}
            )

        # link_occupancy requires connection='chiplet_naive' when adapt_mode != 'none'
        with self.assertRaises(ValueError):
            experiments.resolved_inputs(
                {
                    "architecture": "crossbar",
                    "connection": "xbar",
                    "initiators": {
                        "npu": {
                            "max_outstanding": 16,
                            "min_outstanding": 2,
                            "adapt_mode": "aimd",
                            "adapt_signal": "link_occupancy",
                        }
                    },
                }
            )

    def test_run_dsp_wires_monitored_link_on_chiplet_naive(self):
        run_dsp, _, _, patched = _load_run_dsp_with_stub_m5()
        with mock.patch.dict(sys.modules, patched):
            args = _DummyArgs()
            experiment_config.apply_manifest(
                args,
                {
                    "connection": "chiplet_naive",
                    "memory": "ddr4",
                    "workload": {
                        "type": "ai_kernel",
                        "kernel": "convolution",
                        "size": "large",
                    },
                    "interconnect": {"req_queue_size": 4, "resp_queue_size": 4},
                    "initiators": {
                        "dsp": {"latency_sensitive": True},
                        "mcu": {"latency_sensitive": True},
                        "npu": {
                            "max_outstanding": 64,
                            "adaptive": {
                                "mode": "aimd",
                                "signal": "combined",
                                "min_outstanding": 4,
                            },
                        },
                    },
                },
            )
            system, _, _, _, _, interconnect = run_dsp.build_system(args)
            self.assertIsNotNone(interconnect.link)
            self.assertIs(system.npu.monitored_link, interconnect.link)
            self.assertFalse(hasattr(system.dsp, "monitored_link"))
            self.assertTrue(system.dsp.latency_sensitive)
            self.assertTrue(system.mcu.latency_sensitive)

            # Retry-only signal does not wire monitored_link
            args_retry = _DummyArgs()
            experiment_config.apply_manifest(
                args_retry,
                {
                    "connection": "chiplet_naive",
                    "memory": "ddr4",
                    "initiators": {
                        "npu": {
                            "max_outstanding": 16,
                            "min_outstanding": 2,
                            "adapt_mode": "hysteresis",
                            "adapt_signal": "retry_rate",
                        }
                    },
                },
            )
            system_retry, _, _, _, _, _ = run_dsp.build_system(args_retry)
            self.assertFalse(hasattr(system_retry.npu, "monitored_link"))

            # link_occupancy on xbar rejected in validate()
            args_bad = _DummyArgs()
            experiment_config.apply_manifest(
                args_bad,
                {
                    "connection": "xbar",
                    "memory": "ddr4",
                    "initiators": {
                        "npu": {
                            "max_outstanding": 16,
                            "min_outstanding": 2,
                            "adapt_mode": "aimd",
                            "adapt_signal": "link_occupancy",
                        }
                    },
                },
            )
            with self.assertRaises(ValueError):
                run_dsp.validate(args_bad)


class TestStudyManifestAndHashInvariance(unittest.TestCase):
    def test_plan_grid_on_adaptive_outstanding_study(self):
        study_path = ROOT / "experiments" / "cases" / "adaptive-outstanding-study.json"
        self.assertTrue(study_path.is_file())
        points = experiments.plan_grid(study_path)
        self.assertEqual(len(points), 8)

        modes_seen = set()
        for point in points:
            manifest = point["manifest"]
            self.assertEqual(manifest["architecture"], "chiplet_naive")
            self.assertEqual(manifest["connection"], "chiplet_naive")
            self.assertEqual(manifest["memory"], "ddr4")
            self.assertEqual(manifest["interconnect"]["link_bandwidth"], "16GiB/s")
            self.assertEqual(manifest["interconnect"]["req_queue_size"], 4)
            self.assertEqual(manifest["interconnect"]["resp_queue_size"], 4)
            self.assertTrue(manifest["initiators"]["dsp"]["latency_sensitive"])
            self.assertTrue(manifest["initiators"]["mcu"]["latency_sensitive"])
            npu = manifest["initiators"]["npu"]
            modes_seen.add(
                (npu["adapt_mode"], npu.get("min_outstanding", 1), npu["max_outstanding"])
            )

        self.assertEqual(
            modes_seen,
            {
                ("none", 1, 64),
                ("none", 1, 16),
                ("aimd", 4, 64),
                ("hysteresis", 4, 64),
            },
        )

        # CLI plan-grid check
        completed = subprocess.run(
            [
                sys.executable,
                str(ROOT / "src" / "experiments" / "experiments.py"),
                "plan-grid",
                "--suite",
                str(study_path),
            ],
            text=True,
            capture_output=True,
            check=True,
        )
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["count"], 8)

    def test_existing_configuration_ids_are_invariant(self):
        cases_dir = ROOT / "experiments" / "cases"
        expected_manifest_ids = {
            "mixed-simple.json": "069b0e1cbde2a592",
            "mixed-ddr4.json": "9f0f4db17e1834f8",
            "chiplet-naive-setting.json": "5ab6417a61b56d24",
        }
        for filename, expected_cid in expected_manifest_ids.items():
            resolved = experiments.resolved_inputs(
                experiments.load(cases_dir / filename)
            )
            self.assertEqual(
                experiments.config_id(resolved),
                expected_cid,
                f"configuration_id changed for {filename}",
            )

        suite_a = experiments.plan_grid(cases_dir / "suite-a.json")
        self.assertEqual(len(suite_a), 15)
        self.assertEqual(suite_a[0]["configuration_id"], "92c3c7112d9705ff")
        self.assertEqual(suite_a[-1]["configuration_id"], "8935d7885d6b8511")

        suite_b = experiments.plan_grid(cases_dir / "suite-b.json")
        self.assertEqual(len(suite_b), 96)
        self.assertEqual(suite_b[0]["configuration_id"], "06f90b8088c395e9")
        self.assertEqual(suite_b[-1]["configuration_id"], "f9468335ca4a77da")

    def test_tracked_source_files_complete(self):
        rel_paths = {
            str(path.relative_to(ROOT)) for path in experiments.SOURCE_FILES
        }
        for required in (
            "src/configuration/configurationA/TrafficRunCoordinator.py",
            "src/configuration/configurationA/traffic_run_coordinator.hh",
            "src/configuration/configurationA/traffic_run_coordinator.cc",
            "src/configuration/configurationA/SyntheticInitiatorBase.py",
            "src/configuration/configurationA/synthetic_initiator_base.hh",
            "src/configuration/configurationA/synthetic_initiator_base.cc",
            "src/configuration/interconnect/ChipletLink.py",
            "src/configuration/interconnect/chiplet_link.hh",
            "src/configuration/interconnect/chiplet_link.cc",
        ):
            self.assertIn(required, rel_paths)
        for path in experiments.SOURCE_FILES:
            self.assertTrue(path.is_file(), f"Missing SOURCE_FILES entry: {path}")


if __name__ == "__main__":
    unittest.main()
