#!/usr/bin/env python3
"""Pure-Python unit tests for customizable cache hierarchy validation."""

import json
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HETERO_DIR = REPO_ROOT / "src" / "experiments" / "heterogeneous_architecture"
if str(HETERO_DIR) not in sys.path:
    sys.path.insert(0, str(HETERO_DIR))

from caches import (  # noqa: E402
    build_caches_for_traffic_classes,
    normalize_cache_level_spec,
    normalize_caches_config,
    normalize_initiator_cache_spec,
)
from qos_contracts import (  # noqa: E402
    TRAFFIC_CLASS_PROFILES,
    build_default_contracts_for_classes,
    register_traffic_class,
)
from system_builder import normalize_system_spec  # noqa: E402


class TestCachesConfig(unittest.TestCase):
    def test_level_policies_and_defaults(self):
        incl = normalize_cache_level_spec({"size": "64KiB", "assoc": 4})
        self.assertEqual(incl["write_policy"], "write_back")
        self.assertEqual(incl["allocate_policy"], "write_allocate")
        self.assertEqual(incl["clusivity"], "mostly_incl")
        self.assertFalse(incl["writeback_clean"])
        self.assertEqual(incl["replacement_policy"], "lru")

        excl = normalize_cache_level_spec({
            "size": "512KiB",
            "assoc": 8,
            "clusivity": "mostly_excl",
            "allocate_policy": "no_write_allocate",
            "replacement_policy": "BRRIP",
        })
        self.assertTrue(excl["writeback_clean"])
        self.assertEqual(excl["allocate_policy"], "no_write_allocate")
        self.assertEqual(excl["replacement_policy"], "brrip")

    def test_reject_write_through_and_invalid_options(self):
        with self.assertRaisesRegex(ValueError, "write_through"):
            normalize_cache_level_spec({"write_policy": "write_through"})
        with self.assertRaisesRegex(ValueError, "allocate_policy"):
            normalize_cache_level_spec({"allocate_policy": "invalid"})
        with self.assertRaisesRegex(ValueError, "clusivity"):
            normalize_cache_level_spec({"clusivity": "strict_incl"})
        with self.assertRaisesRegex(ValueError, "replacement_policy"):
            normalize_cache_level_spec({"replacement_policy": "magic"})

    def test_split_vs_unified_validation(self):
        split = normalize_initiator_cache_spec({
            "structure": "split",
            "l1i": {"size": "32KiB", "assoc": 4},
            "l1d": {"size": "32KiB", "assoc": 4, "allocate_policy": "no_write_allocate"},
            "l2": {"size": "256KiB", "assoc": 8, "clusivity": "mostly_excl"},
        })
        self.assertEqual(split["structure"], "split")
        self.assertTrue(split["l1i"]["is_read_only"])
        self.assertFalse(split["l1d"]["is_read_only"])

        with self.assertRaisesRegex(ValueError, "both 'l1i' and 'l1d'"):
            normalize_initiator_cache_spec({"structure": "split", "l1i": {"size": "32KiB"}})
        with self.assertRaisesRegex(ValueError, "structure='split'"):
            normalize_initiator_cache_spec({"structure": "unified", "l1i": {"size": "32KiB"}})

    def test_selective_shared_and_manifest_validation(self):
        manifest_path = REPO_ROOT / "experiments" / "cases" / "qwen-slm-cached.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        norm = normalize_caches_config(manifest["caches"], ("dsp", "npu", "mcu"))
        self.assertEqual(set(norm["initiators"]), {"npu", "dsp"})
        self.assertEqual(norm["shared"]["ai_rt_llc"]["initiators"], ["npu", "dsp"])

        with self.assertRaisesRegex(ValueError, "multiple shared caches"):
            normalize_caches_config({
                "shared": {
                    "s0": {"initiators": ["npu"], "size": "256KiB"},
                    "s1": {"initiators": ["npu"], "size": "256KiB"},
                }
            }, ("dsp", "npu", "mcu"))

    def test_system_builder_per_initiator_and_shared_cache_validation(self):
        base_path = REPO_ROOT / "experiments" / "cases" / "custom-multichiplet-slm.json"
        m = json.loads(base_path.read_text(encoding="utf-8"))
        m["system"]["initiators"]["slm_npu"]["cache"] = {
            "structure": "unified",
            "l1": {"size": "64KiB", "allocate_policy": "no_write_allocate"},
            "l2": {"size": "256KiB", "clusivity": "mostly_excl"},
        }
        m["system"]["shared_caches"] = {
            "ai_l2": {"initiators": ["slm_npu", "pipe_npu"], "size": "512KiB"}
        }
        norm = normalize_system_spec(m)
        self.assertIn("cache", norm["initiators"]["slm_npu"])
        self.assertIn("ai_l2", norm["shared_caches"])

        # Cross-chiplet shared cache must be rejected.
        m["system"]["shared_caches"] = {
            "bad_cross_die": {"initiators": ["slm_npu", "dsp_0"], "size": "512KiB"}
        }
        with self.assertRaisesRegex(ValueError, "same chiplet"):
            normalize_system_spec(m)

    def test_traffic_class_auto_qos_and_auto_caches(self):
        manifest_path = REPO_ROOT / "experiments" / "cases" / "qwen-slm-auto-qos.json"
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        contracts = build_default_contracts_for_classes(m["initiators"])
        targets = {c["target"] for c in contracts}
        self.assertEqual(targets, {"class:latency_sensitive", "class:bandwidth_starving", "class:control"})

        caches = build_caches_for_traffic_classes(m["initiators"])
        self.assertEqual(set(caches["initiators"]), {"dsp", "mcu"})
        self.assertEqual(caches["initiators"]["dsp"]["l1"]["size"], "32KiB")
        self.assertEqual(caches["initiators"]["mcu"]["l1"]["size"], "16KiB")
        self.assertNotIn("npu", caches["initiators"])

        register_traffic_class("custom_test_cls", {
            "priority": 1,
            "default_contract": {"mode": "hard", "metric": "p95_read_latency_ns", "op": "<=", "threshold": 50.0},
            "cache_profile": None,
        }, overwrite=True)
        try:
            custom_c = build_default_contracts_for_classes({"x": {"traffic_class": "custom_test_cls"}})
            self.assertEqual(custom_c[0]["threshold"], 50.0)
        finally:
            TRAFFIC_CLASS_PROFILES.pop("custom_test_cls", None)


if __name__ == "__main__":
    unittest.main()
