#!/usr/bin/env python3
"""Unit tests for the modular multi-initiator, multi-chiplet system builder."""

import pathlib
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

import experiments
import system_builder
from system_builder import (
    HBM2_INTERLEAVE_BYTES,
    INITIATOR_REGISTRY,
    PLANNED_COMPONENT_KINDS,
    ComponentAdapter,
    fits_hbm2_stripe,
    get_initiator_adapter,
    instantiate_custom_topology,
    normalize_system_spec,
    parse_memory_size_bytes,
    preset_to_system_spec,
    profiles_from_system_spec,
    register_initiator_adapter,
    registered_component_kinds,
    unregister_initiator_adapter,
)
from workloads import KERNELS


def _collect_all_ranges(normalized_spec, cache_line_size=64, memory_type="simple"):
    ranges = []
    for iid, ispec in normalized_spec["initiators"].items():
        adapter = get_initiator_adapter(ispec["role"])
        for entry in adapter.address_footprint(
            ispec,
            instance_id=iid,
            cache_line_size=cache_line_size,
            memory_type=memory_type,
        ):
            start, end = entry[0], entry[1]
            ranges.append((iid, start, end))
    return ranges


class SystemBuilderImportAndTopologyTests(unittest.TestCase):
    def test_pure_python_import_does_not_load_m5(self):
        self.assertNotIn("m5", sys.modules)
        self.assertEqual(set(registered_component_kinds()), {"dsp", "npu", "mcu", "scheduler"})

    def test_single_die_monolithic_xbar_defaults_memory_chiplet(self):
        manifest = {
            "configuration": "custom",
            "memory": "simple",
            "mem_size": "16MiB",
            "system": {
                "chiplets": {"die0": {"width": 32}},
                "initiators": {
                    "dsp_0": {"role": "dsp"},
                    "npu_0": {
                        "role": "npu",
                        "workload": {"type": "ai_kernel", "kernel": "gemm", "size": "small"},
                    },
                },
            },
        }
        spec = normalize_system_spec(manifest)
        self.assertEqual(spec["memory_chiplet"], "die0")
        self.assertEqual(spec["links"], [])
        self.assertEqual(spec["chiplets"]["die0"]["width"], 32)
        self.assertEqual(list(spec["initiators"].keys()), ["dsp_0", "npu_0"])

    def test_two_die_naive_chiplet_topology(self):
        manifest = {
            "configuration": "custom",
            "memory": "ddr4",
            "system": {
                "chiplets": {"die0": {}, "die1": {}},
                "memory_chiplet": "die1",
                "links": [
                    {
                        "name": "link_0_1",
                        "src": "die0",
                        "dst": "die1",
                        "link_delay": "5ns",
                        "link_bandwidth": "16GiB/s",
                        "req_queue_size": 8,
                        "resp_queue_size": 8,
                        "flow_control": "none",
                    }
                ],
                "initiators": {
                    "dsp_0": {"role": "dsp", "chiplet": "die0"},
                    "mcu_0": {"role": "mcu", "chiplet": "die0"},
                },
            },
        }
        spec = normalize_system_spec(manifest)
        self.assertEqual(spec["memory_chiplet"], "die1")
        self.assertEqual(len(spec["links"]), 1)
        self.assertEqual(spec["links"][0]["src"], "die0")
        self.assertEqual(spec["links"][0]["dst"], "die1")

    def test_three_die_chain_topology(self):
        manifest = {
            "configuration": "custom",
            "memory": "ddr4",
            "system": {
                "chiplets": {"die0": {}, "die1": {}, "mem_die": {}},
                "memory_chiplet": "mem_die",
                "links": [
                    {"name": "link_0_1", "src": "die0", "dst": "die1", "req_queue_size": 4, "resp_queue_size": 4},
                    {"name": "link_1_mem", "src": "die1", "dst": "mem_die", "req_queue_size": 8, "resp_queue_size": 8},
                ],
                "initiators": {
                    "npu_far": {"role": "npu", "chiplet": "die0"},
                    "dsp_mid": {"role": "dsp", "chiplet": "die1"},
                    "mcu_near": {"role": "mcu", "chiplet": "mem_die"},
                },
            },
        }
        spec = normalize_system_spec(manifest)
        active_chiplets, active_links, hops = system_builder._active_chiplet_subgraph(spec)
        self.assertEqual(active_chiplets, {"die0", "die1", "mem_die"})
        self.assertEqual(active_links, {"link_0_1", "link_1_mem"})
        self.assertEqual(hops, {"mem_die": 0, "die1": 1, "die0": 2})

    def test_three_die_star_preset_manifest_validates_and_is_idempotent(self):
        preset_path = ROOT / "experiments" / "cases" / "custom-multichiplet-preset.json"
        self.assertTrue(preset_path.is_file())
        manifest = experiments.load(preset_path)
        spec1 = normalize_system_spec(manifest)
        self.assertEqual(spec1["memory_chiplet"], "mem_hub_die")
        self.assertEqual(
            set(spec1["chiplets"].keys()),
            {"compute_npu_die", "compute_rt_die", "mem_hub_die"},
        )
        self.assertEqual(
            list(spec1["initiators"].keys()),
            ["npu_0", "npu_1", "dsp_0", "mcu_0"],
        )
        for lnk in spec1["links"]:
            self.assertEqual(lnk["link_bandwidth"], "16GiB/s")
            self.assertEqual(lnk["link_delay"], "5ns")
            self.assertEqual(lnk["req_queue_size"], 4)
            self.assertEqual(lnk["resp_queue_size"], 4)
            self.assertEqual(lnk["flow_control"], "none")

        # Re-normalizing an already-normalized system must be strictly idempotent.
        spec2 = normalize_system_spec({**manifest, "system": spec1})
        self.assertEqual(spec1, spec2)

        resolved1 = experiments.resolved_inputs(manifest)
        resolved2 = experiments.resolved_inputs(resolved1)
        self.assertEqual(experiments.config_id(resolved1), experiments.config_id(resolved2))

    def test_four_die_hierarchical_star_hub_to_mem_die(self):
        manifest = {
            "configuration": "custom",
            "mem_size": "32MiB",
            "system": {
                "chiplets": {
                    "compute_a": {},
                    "compute_b": {},
                    "hub": {"width": 32},
                    "mem_die": {"width": 32},
                },
                "memory_chiplet": "mem_die",
                "links": [
                    {"src": "compute_a", "dst": "hub"},
                    {"src": "compute_b", "dst": "hub"},
                    {"src": "hub", "dst": "mem_die"},
                ],
                "initiators": {
                    "npu_a": {"role": "npu", "chiplet": "compute_a"},
                    "npu_b": {"role": "npu", "chiplet": "compute_b"},
                },
            },
        }
        spec = normalize_system_spec(manifest)
        _, _, hops = system_builder._active_chiplet_subgraph(spec)
        self.assertEqual(hops["compute_a"], 2)
        self.assertEqual(hops["compute_b"], 2)
        self.assertEqual(hops["hub"], 1)
        self.assertEqual(hops["mem_die"], 0)

    def test_preset_to_system_spec_config_a(self):
        xbar_spec = preset_to_system_spec("config_a", connection="xbar")
        norm_xbar = normalize_system_spec({"configuration": "custom", "system": xbar_spec})
        self.assertEqual(list(norm_xbar["initiators"].keys()), ["dsp", "npu", "mcu"])
        self.assertEqual(norm_xbar["links"], [])

        chiplet_spec = preset_to_system_spec(
            "config_a",
            connection="chiplet_naive",
            interconnect={"link_delay": "10ns", "req_queue_size": 4, "resp_queue_size": 4},
        )
        norm_chiplet = normalize_system_spec({"configuration": "custom", "system": chiplet_spec})
        self.assertEqual(norm_chiplet["memory_chiplet"], "die1")
        self.assertEqual(norm_chiplet["links"][0]["link_delay"], "10ns")
        self.assertEqual(norm_chiplet["links"][0]["req_queue_size"], 4)


class TopologyGraphRejectionTests(unittest.TestCase):
    def _base_manifest(self, links, chiplets=None, memory_chiplet="mem_die", initiators=None):
        return {
            "configuration": "custom",
            "system": {
                "chiplets": chiplets or {"die0": {}, "die1": {}, "mem_die": {}},
                "memory_chiplet": memory_chiplet,
                "links": links,
                "initiators": initiators or {"dsp_0": {"role": "dsp", "chiplet": "die0"}},
            },
        }

    def test_rejects_two_node_and_three_node_cycles(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            normalize_system_spec(
                self._base_manifest(
                    links=[
                        {"src": "die0", "dst": "die1"},
                        {"src": "die1", "dst": "die0"},
                    ]
                )
            )
        with self.assertRaisesRegex(ValueError, "cycle"):
            normalize_system_spec(
                self._base_manifest(
                    links=[
                        {"src": "die0", "dst": "die1"},
                        {"src": "die1", "dst": "mem_die"},
                        {"src": "mem_die", "dst": "die0"},
                    ]
                )
            )

    def test_rejects_self_loop_cycle(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            normalize_system_spec(
                self._base_manifest(links=[{"src": "die0", "dst": "die0"}])
            )

    def test_rejects_disconnected_initiator_chiplet(self):
        with self.assertRaisesRegex(ValueError, "disconnected initiator chiplet"):
            normalize_system_spec(
                self._base_manifest(
                    links=[{"src": "die1", "dst": "mem_die"}],
                    initiators={
                        "dsp_0": {"role": "dsp", "chiplet": "die0"},
                        "mcu_0": {"role": "mcu", "chiplet": "die1"},
                    },
                )
            )

    def test_rejects_out_degree_greater_than_one(self):
        with self.assertRaisesRegex(ValueError, "out-degree"):
            normalize_system_spec(
                self._base_manifest(
                    links=[
                        {"name": "l1", "src": "die0", "dst": "die1"},
                        {"name": "l2", "src": "die0", "dst": "mem_die"},
                        {"name": "l3", "src": "die1", "dst": "mem_die"},
                    ]
                )
            )

    def test_rejects_outgoing_link_from_memory_chiplet(self):
        with self.assertRaisesRegex(ValueError, "memory_chiplet.*outgoing"):
            normalize_system_spec(
                self._base_manifest(
                    chiplets={"die0": {}, "mem_die": {}},
                    links=[{"src": "mem_die", "dst": "die0"}],
                    initiators={"dsp_0": {"role": "dsp", "chiplet": "mem_die"}},
                )
            )

    def test_rejects_invalid_flow_control_and_nonpositive_queues(self):
        with self.assertRaisesRegex(ValueError, "flow_control"):
            normalize_system_spec(
                self._base_manifest(
                    chiplets={"die0": {}, "mem_die": {}},
                    links=[{"src": "die0", "dst": "mem_die", "flow_control": "credit"}],
                )
            )
        for bad_q in (0, -2):
            with self.assertRaisesRegex(ValueError, "req_queue_size"):
                normalize_system_spec(
                    self._base_manifest(
                        chiplets={"die0": {}, "mem_die": {}},
                        links=[{"src": "die0", "dst": "mem_die", "req_queue_size": bad_q}],
                    )
                )
            with self.assertRaisesRegex(ValueError, "resp_queue_size"):
                normalize_system_spec(
                    self._base_manifest(
                        chiplets={"die0": {}, "mem_die": {}},
                        links=[{"src": "die0", "dst": "mem_die", "resp_queue_size": bad_q}],
                    )
                )

    def test_requires_memory_chiplet_when_multiple_chiplets(self):
        with self.assertRaisesRegex(ValueError, "memory_chiplet is required"):
            normalize_system_spec(
                {
                    "configuration": "custom",
                    "system": {
                        "chiplets": {"die0": {}, "die1": {}},
                        "links": [{"src": "die0", "dst": "die1"}],
                        "initiators": {"dsp_0": {"role": "dsp", "chiplet": "die0"}},
                    },
                }
            )


class AddressAllocationAndHBM2Tests(unittest.TestCase):
    def test_auto_address_five_initiators_non_overlapping_and_aligned(self):
        manifest = {
            "configuration": "custom",
            "memory": "ddr4",
            "mem_size": "64MiB",
            "cache_line_size": 64,
            "num_blocks": 4,
            "system": {
                "chiplets": {"die0": {}},
                "initiators": {
                    "npu_conv": {
                        "role": "npu",
                        "workload": {"type": "ai_kernel", "kernel": "convolution", "size": "medium"},
                    },
                    "npu_gemm": {
                        "role": "npu",
                        "workload": {"type": "ai_kernel", "kernel": "gemm", "size": "medium"},
                    },
                    "npu_attn": {
                        "role": "npu",
                        "workload": {"type": "ai_kernel", "kernel": "attention"},
                    },
                    "dsp_0": {"role": "dsp"},
                    "mcu_0": {"role": "mcu"},
                },
            },
        }
        spec = normalize_system_spec(manifest)
        ranges = _collect_all_ranges(spec, cache_line_size=64, memory_type="ddr4")
        self.assertGreaterEqual(len(ranges), 13)
        mem_limit = parse_memory_size_bytes("64MiB")
        for idx, (owner, start, end) in enumerate(ranges):
            self.assertEqual(start % 4096, 0, f"{owner} base {hex(start)} not 4KiB aligned")
            self.assertEqual(start % 64, 0, f"{owner} base {hex(start)} not cache-line aligned")
            self.assertLess(start, end)
            self.assertLessEqual(end, mem_limit)
            for other_owner, other_start, other_end in ranges[:idx]:
                self.assertFalse(
                    start < other_end and other_start < end,
                    f"overlap between {owner} [{hex(start)}, {hex(end)}) "
                    f"and {other_owner} [{hex(other_start)}, {hex(other_end)})",
                )

    def test_hbm2_stripe_compliance_and_rejection(self):
        valid_hbm2 = {
            "configuration": "custom",
            "memory": "hbm2",
            "mem_size": "32MiB",
            "num_blocks": 4,
            "system": {
                "chiplets": {"die0": {}, "mem_die": {}},
                "memory_chiplet": "mem_die",
                "links": [{"src": "die0", "dst": "mem_die"}],
                "initiators": {
                    "npu_0": {
                        "role": "npu",
                        "chiplet": "die0",
                        "workload": {"type": "ai_kernel", "kernel": "convolution", "size": "small"},
                    },
                    "npu_1": {
                        "role": "npu",
                        "chiplet": "die0",
                        "workload": {"type": "ai_kernel", "kernel": "rnn"},
                    },
                    "dsp_0": {"role": "dsp", "chiplet": "die0"},
                    "mcu_0": {"role": "mcu", "chiplet": "die0"},
                },
            },
        }
        spec = normalize_system_spec(valid_hbm2)
        profiles = profiles_from_system_spec(spec)
        self.assertEqual(len(profiles), 4)
        for iid, prof in profiles.items():
            self.assertLessEqual(prof.request_size, HBM2_INTERLEAVE_BYTES)
            self.assertEqual(prof.input_base % HBM2_INTERLEAVE_BYTES, 0)
            self.assertEqual(prof.output_base % HBM2_INTERLEAVE_BYTES, 0)
            if prof.traffic_style in KERNELS:
                self.assertEqual(prof.region_size % HBM2_INTERLEAVE_BYTES, 0)

        # Wide 128B request crosses a 64B HBM2 stripe and must be rejected.
        wide_hbm2 = {
            "configuration": "custom",
            "memory": "hbm2",
            "cache_line_size": 128,
            "system": {
                "chiplets": {"die0": {}},
                "initiators": {
                    "dsp_0": {"role": "dsp", "request_size": 128, "stride": 128},
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "HBM2 requests must fit within a single 64-byte stripe"):
            normalize_system_spec(wide_hbm2)

        # Strided 96B AI-kernel access with 64B request crosses a 64B HBM2 stripe on step 1.
        strided_hbm2 = {
            "configuration": "custom",
            "memory": "hbm2",
            "system": {
                "chiplets": {"die0": {}},
                "initiators": {
                    "npu_0": {
                        "role": "npu",
                        "workload": {"type": "ai_kernel", "kernel": "gemm"},
                        "stride": 96,
                    },
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "HBM2 requests must fit within a single 64-byte stripe"):
            normalize_system_spec(strided_hbm2)

    def test_mem_size_overflow_rejected(self):
        manifest = {
            "configuration": "custom",
            "mem_size": "16KiB",
            "num_blocks": 8,
            "system": {
                "chiplets": {"die0": {}},
                "initiators": {
                    "dsp_0": {"role": "dsp"},
                    "dsp_1": {"role": "dsp"},
                    "npu_0": {"role": "npu"},
                    "mcu_0": {"role": "mcu"},
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "exceeds mem_size"):
            normalize_system_spec(manifest)


class ComponentAdapterRegistryTests(unittest.TestCase):
    def test_planned_unregistered_kinds_fail_with_actionable_error(self):
        self.assertIn("cpu", PLANNED_COMPONENT_KINDS)
        self.assertIn("gpu", PLANNED_COMPONENT_KINDS)
        for planned_kind in ("cpu", "gpu", "shub", "cache", "local_memory"):
            with self.assertRaisesRegex(
                ValueError,
                rf"component kind '{planned_kind}' is recognized as a planned extension "
                r"but has no registered adapter",
            ):
                normalize_system_spec(
                    {
                        "configuration": "custom",
                        "system": {
                            "chiplets": {"die0": {}},
                            "initiators": {"unit_0": {"kind": planned_kind}},
                        },
                    }
                )

    def test_unknown_unplanned_kind_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown component kind 'quantum_unit'"):
            normalize_system_spec(
                {
                    "configuration": "custom",
                    "system": {
                        "chiplets": {"die0": {}},
                        "initiators": {"q0": {"kind": "quantum_unit"}},
                    },
                }
            )

    def test_custom_multiport_adapter_registration_and_wiring(self):
        class MockDualPortCpuAdapter(ComponentAdapter):
            kind = "mock_cpu"
            participates_in_run_coordinator = False

            def validate(self, spec, *, instance_id="", **kwargs):
                chiplet = spec.get("chiplet", "die0")
                footprint = int(spec.get("footprint_bytes", 8192))
                return {
                    "role": self.kind,
                    "chiplet": chiplet,
                    "footprint_bytes": footprint,
                    "auto_address": "base_addr" not in spec,
                    **({"base_addr": spec["base_addr"]} if "base_addr" in spec else {}),
                }

            def address_footprint(self, spec, **kwargs):
                base = spec["base_addr"]
                return [
                    (base, base + 4096, "icache_region"),
                    (base + 4096, base + spec["footprint_bytes"], "dcache_region"),
                ]

            def instantiate(self, system, instance_id, spec, **kwargs):
                cpu_obj = types.SimpleNamespace(
                    icache_port=f"{instance_id}.icache_port",
                    dcache_port=f"{instance_id}.dcache_port",
                )
                setattr(system, instance_id, cpu_obj)
                return cpu_obj, (cpu_obj.icache_port, cpu_obj.dcache_port)

        register_initiator_adapter("mock_cpu", MockDualPortCpuAdapter())
        self.addCleanup(unregister_initiator_adapter, "mock_cpu")
        self.assertIn("mock_cpu", system_builder.REGISTERED_COMPONENT_KINDS)
        self.assertIn("mock_cpu", INITIATOR_REGISTRY)

        manifest = {
            "configuration": "custom",
            "mem_size": "16MiB",
            "system": {
                "chiplets": {"cpu_die": {}, "mem_die": {}},
                "memory_chiplet": "mem_die",
                "links": [{"name": "link_cpu_mem", "src": "cpu_die", "dst": "mem_die"}],
                "initiators": {
                    "cpu_0": {"kind": "mock_cpu", "chiplet": "cpu_die", "footprint_bytes": 8192},
                    "dsp_0": {"role": "dsp", "chiplet": "cpu_die"},
                },
            },
        }
        spec = normalize_system_spec(manifest)
        self.assertEqual(spec["initiators"]["cpu_0"]["base_addr"], 0)
        self.assertGreaterEqual(spec["initiators"]["dsp_0"]["input_base"], 8192)

        # Mock m5.objects to verify generic multi-port wiring without requiring gem5 runtime.
        class FakeXBar:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.cpu_ports = []
                self.mem_ports = []

            @property
            def cpu_side_ports(self):
                return self

            @cpu_side_ports.setter
            def cpu_side_ports(self, port):
                self.cpu_ports.append(port)

            @property
            def mem_side_ports(self):
                return self

            @mem_side_ports.setter
            def mem_side_ports(self, port):
                self.mem_ports.append(port)

        class FakeLink:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.cpu_side_port = "fake_link.cpu_side_port"
                self.mem_side_port = None

        class FakeInitiator:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.port = f"initiator_port({kwargs['summary_path']})"

        class FakeCoordinator:
            def __init__(self, expected_agents):
                self.expected_agents = expected_agents

        fake_m5 = types.ModuleType("m5")
        fake_m5_objects = types.ModuleType("m5.objects")
        fake_m5_objects.NoncoherentXBar = FakeXBar
        fake_m5_objects.ChipletLink = FakeLink
        fake_m5_objects.DspInitiator = FakeInitiator
        fake_m5_objects.NpuInitiator = FakeInitiator
        fake_m5_objects.McuInitiator = FakeInitiator
        fake_m5_objects.TrafficRunCoordinator = FakeCoordinator
        fake_m5.objects = fake_m5_objects

        fake_system = types.SimpleNamespace()
        fake_target = types.SimpleNamespace(upstream_port="mem_target.upstream_port")
        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(
                sys.modules, {"m5": fake_m5, "m5.objects": fake_m5_objects}
            ):
                enabled, meta = instantiate_custom_topology(
                    fake_system,
                    spec,
                    fake_target,
                    64,
                    "10ms",
                    tmpdir,
                    "dsp_summary.json",
                    "ddr4",
                    "MemCtrl + DDR4",
                )
        self.assertEqual(enabled, ["cpu_0", "dsp_0"])
        # Only dsp_0 participates in TrafficRunCoordinator; mock_cpu opted out.
        self.assertEqual(fake_system.coordinator.expected_agents, 1)
        # Both icache_port and dcache_port of cpu_0 plus dsp_0.port wired to xbar_cpu_die.
        self.assertIn("cpu_0.icache_port", fake_system.xbar_cpu_die.cpu_ports)
        self.assertIn("cpu_0.dcache_port", fake_system.xbar_cpu_die.cpu_ports)
        self.assertEqual(len(fake_system.xbar_cpu_die.cpu_ports), 3)
        self.assertEqual(fake_system.xbar_cpu_die.mem_ports, ["fake_link.cpu_side_port"])
        self.assertEqual(fake_system.xbar_mem_die.mem_ports, ["mem_target.upstream_port"])
        self.assertEqual(meta["initiator_hops_to_memory"], {"cpu_0": 1, "dsp_0": 1})


class DriverCompatibilityAndMetricsTests(unittest.TestCase):
    def test_configuration_id_invariance_on_baseline_manifests(self):
        expected_ids = {
            "mixed-simple.json": "069b0e1cbde2a592",
            "mixed-ddr4.json": "9f0f4db17e1834f8",
            "chiplet-naive-setting.json": "5ab6417a61b56d24",
        }
        for filename, expected_cid in expected_ids.items():
            path = ROOT / "experiments" / "cases" / filename
            resolved = experiments.resolved_inputs(experiments.load(path))
            self.assertNotIn("system", resolved)
            self.assertEqual(
                experiments.config_id(resolved),
                expected_cid,
                f"configuration_id changed for {filename}",
            )

    def test_multi_link_chiplet_stats_aggregation(self):
        stats_content = """
---------- Begin Simulation Statistics ----------
system.link_npu_hub.packetsTraversed              400
system.link_npu_hub.reqQueueFullStalls             12
system.link_npu_hub.respQueueFullStalls             3
system.link_npu_hub.retryRequestsSent              10
system.link_npu_hub.peakReqQueueOccupancy           4
system.link_npu_hub.meanTraversalTicks           8500
system.link_rt_hub.packetsTraversed               100
system.link_rt_hub.reqQueueFullStalls               2
system.link_rt_hub.respQueueFullStalls              1
system.link_rt_hub.retryRequestsSent                2
system.link_rt_hub.peakReqQueueOccupancy            2
system.link_rt_hub.meanTraversalTicks            6000
---------- End Simulation Statistics ----------
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            out = pathlib.Path(tmpdir)
            (out / "stats.txt").write_text(stats_content, encoding="utf-8")
            metrics = experiments.extract_interconnect_metrics(out)
        self.assertEqual(metrics["packets_traversed"], 500)
        self.assertEqual(metrics["req_queue_full_stalls"], 14)
        self.assertEqual(metrics["resp_queue_full_stalls"], 4)
        self.assertEqual(metrics["retry_requests_sent"], 12)
        self.assertEqual(metrics["peak_req_queue_occupancy"], 4)
        # Packet-weighted mean: (400 * 8500 + 100 * 6000) / 500 = 8000.0
        self.assertAlmostEqual(metrics["mean_link_traversal_ticks"], 8000.0)


if __name__ == "__main__":
    unittest.main()
