#!/usr/bin/env python3
"""Reproducible crossbar regression and bounded sweep driver."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import pathlib
import platform
import re
import subprocess
import sys
import tempfile
import time
import textwrap
import uuid

SCHEMA = 1
POLICY = {"version": 1, "rtol": 1e-6, "atol_ns": 1e-6, "atol_GBps": 1e-6}
HERE = pathlib.Path(__file__).resolve().parents[2]
HETERO_DIR = HERE / "src/experiments/heterogeneous_architecture"
if str(HETERO_DIR) not in sys.path:
    sys.path.insert(0, str(HETERO_DIR))
if str(HERE / "src/experiments") not in sys.path:
    sys.path.insert(0, str(HERE / "src/experiments"))

from qos_contracts import evaluate_qos_contracts, validate_qos_contracts
from heterogeneous_architecture.fairness import compute_fairness_metrics

GEM5_ROOT = HERE.parent / "gem5"
GEM5_BUILDS = ("Garnet_standalone", "ALL") if sys.platform == "darwin" else ("ALL", "Garnet_standalone")
GEM5_BINARIES = tuple(GEM5_ROOT / "build" / name / "gem5.opt" for name in GEM5_BUILDS)
DEFAULT_GEM5 = next((path for path in GEM5_BINARIES if os.access(path, os.X_OK)), GEM5_BINARIES[0])
SIM = HERE / "src/experiments/heterogeneous_architecture/run_dsp.py"
from system_builder import normalize_system_spec, parse_memory_size_bytes

SOURCE_FILES = [SIM, HERE / "src/experiments/heterogeneous_architecture/experiment_config.py",
                HERE / "src/experiments/heterogeneous_architecture/interconnects.py",
                HERE / "src/experiments/heterogeneous_architecture/memory_targets.py",
                HERE / "src/experiments/heterogeneous_architecture/workloads.py",
                HERE / "src/experiments/heterogeneous_architecture/metrics.py",
                HERE / "src/experiments/heterogeneous_architecture/qos_contracts.py",
                HERE / "src/experiments/heterogeneous_architecture/system_builder.py",
                HERE / "src/experiments/heterogeneous_architecture/fairness.py",
                HERE / "src/configuration/configurationA/TrafficRunCoordinator.py",
                HERE / "src/configuration/configurationA/traffic_run_coordinator.hh",
                HERE / "src/configuration/configurationA/traffic_run_coordinator.cc",
                HERE / "src/configuration/configurationA/SyntheticInitiatorBase.py",
                HERE / "src/configuration/configurationA/synthetic_initiator_base.hh",
                HERE / "src/configuration/configurationA/synthetic_initiator_base.cc",
                HERE / "src/configuration/interconnect/ChipletLink.py",
                HERE / "src/configuration/interconnect/chiplet_link.hh",
                HERE / "src/configuration/interconnect/chiplet_link.cc",
                HERE / "src/experiments/experiments.py"]

CHIPLET_INTERCONNECT_DEFAULTS = {
    "link_delay": "5ns",
    "link_bandwidth": "16GiB/s",
    "req_queue_size": 16,
    "resp_queue_size": 16,
    "flow_control": "none",
}
INTERCONNECT_STAT_ALIASES = {
    "packets_traversed": ("packets_traversed", "packetsTraversed"),
    "req_queue_full_stalls": ("req_queue_full_stalls", "reqQueueFullStalls"),
    "resp_queue_full_stalls": ("resp_queue_full_stalls", "respQueueFullStalls"),
    "retry_requests_sent": ("retry_requests_sent", "retryRequestsSent"),
    "peak_req_queue_occupancy": ("peak_req_queue_occupancy", "peakReqQueueOccupancy"),
    "peak_resp_queue_occupancy": ("peak_resp_queue_occupancy", "peakRespQueueOccupancy"),
    "mean_link_traversal_ticks": (
        "mean_link_traversal_ticks", "mean_traversal_ticks",
        "meanLinkTraversalTicks", "meanTraversalTicks",
    ),
}
INTERCONNECT_INT_METRICS = {
    "packets_traversed", "req_queue_full_stalls", "resp_queue_full_stalls",
    "retry_requests_sent", "peak_req_queue_occupancy", "peak_resp_queue_occupancy",
}
MEMORY_TARGETS = ("simple", "ddr3", "ddr4", "ddr5", "hbm2")
WORKLOAD_SIZES = ("default", "small", "medium", "large")
LATENCY_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:ps|ns|us|ms|s)$")
BANDWIDTH_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:[KMGT]i?B|[KMGT]?b)/s$")
INITIATOR_ID_RE = re.compile(r"^[a-zA-Z0-9_]+$")
INITIATOR_POSITIVE_INT_FIELDS = (
    "max_outstanding",
    "min_outstanding",
    "num_blocks",
    "adapt_step_up",
    "adapt_step_down",
)
INITIATOR_NONNEG_INT_FIELDS = ("payload_seed",)
INITIATOR_LATENCY_FIELDS = (
    "request_spacing",
    "compute_delay",
    "idle_gap",
    "start_offset",
    "adapt_interval",
)
INITIATOR_BOOL_FIELDS = ("latency_sensitive",)
INITIATOR_STRING_FIELDS = ("traffic_class",)
INITIATOR_FLOAT_FIELDS = (
    "adapt_high_threshold",
    "adapt_low_threshold",
    "adapt_decrease_factor",
)
INITIATOR_ADAPT_MODE_FIELDS = ("adapt_mode",)
INITIATOR_ADAPT_SIGNAL_FIELDS = ("adapt_signal",)
INITIATOR_SWEEP_FIELDS = (
    *INITIATOR_POSITIVE_INT_FIELDS,
    *INITIATOR_NONNEG_INT_FIELDS,
    *INITIATOR_LATENCY_FIELDS,
    *INITIATOR_BOOL_FIELDS,
    *INITIATOR_STRING_FIELDS,
    *INITIATOR_FLOAT_FIELDS,
    *INITIATOR_ADAPT_MODE_FIELDS,
    *INITIATOR_ADAPT_SIGNAL_FIELDS,
)
INITIATOR_SWEEP_RE = re.compile(
    r"^(?:system\.)?initiators\.([a-zA-Z0-9_]+)\.("
    + "|".join(INITIATOR_SWEEP_FIELDS)
    + r")$"
)
INITIATOR_DICT_AXIS_RE = re.compile(r"^(?:system\.)?initiators\.([a-zA-Z0-9_]+)$")
INITIATOR_NOMINAL_DEFAULTS = {
    "dsp": {
        "max_outstanding": 1,
        "request_spacing": "1ns",
        "compute_delay": "100ns",
        "idle_gap": "1us",
        "start_offset": "0ns",
        "payload_seed": 0xD5,
    },
    "npu": {
        "max_outstanding": 8,
        "request_spacing": "2ns",
        "compute_delay": "0ns",
        "idle_gap": "0ns",
        "start_offset": "0ns",
        "payload_seed": 0x4E,
    },
    "mcu": {
        "max_outstanding": 1,
        "request_spacing": "250ns",
        "compute_delay": "0ns",
        "idle_gap": "2us",
        "start_offset": "0ns",
        "payload_seed": 0x4D,
    },
}
GENERIC_INITIATOR_DEFAULTS = {
    "max_outstanding": 8,
    "request_spacing": "1ns",
    "compute_delay": "0ns",
    "idle_gap": "0ns",
    "start_offset": "0ns",
    "payload_seed": 0,
}
SWEEP_PARAMETERS = {
    "interconnect.width",
    "initiators.npu.max_outstanding",
    "initiators.npu.min_outstanding",
    "initiators.npu.adapt_mode",
    "initiators.npu.adapt_signal",
    "interconnect.link_delay",
    "interconnect.link_bandwidth",
    "interconnect.req_queue_size",
    "interconnect.resp_queue_size",
    "memory",
    "workload.size",
}
INITIATOR_OVERRIDE_KEYS = {
    "num_blocks",
    "request_size",
    "stride",
    "burst_count",
    "read_burst_count",
    "write_burst_count",
    "request_spacing",
    "compute_delay",
    "idle_gap",
    "max_outstanding",
    "min_outstanding",
    "start_offset",
    "traffic_class",
    "latency_sensitive",
    "adapt_mode",
    "adapt_signal",
    "adapt_interval",
    "adapt_high_threshold",
    "adapt_low_threshold",
    "adapt_step_up",
    "adapt_step_down",
    "adapt_decrease_factor",
    "adaptive",
}
ADAPTIVE_SUBKEY_TO_FIELD = {
    "mode": "adapt_mode",
    "adapt_mode": "adapt_mode",
    "signal": "adapt_signal",
    "adapt_signal": "adapt_signal",
    "min_outstanding": "min_outstanding",
    "max_outstanding": "max_outstanding",
    "interval": "adapt_interval",
    "adapt_interval": "adapt_interval",
    "high_threshold": "adapt_high_threshold",
    "adapt_high_threshold": "adapt_high_threshold",
    "low_threshold": "adapt_low_threshold",
    "adapt_low_threshold": "adapt_low_threshold",
    "step_up": "adapt_step_up",
    "adapt_step_up": "adapt_step_up",
    "step_down": "adapt_step_down",
    "adapt_step_down": "adapt_step_down",
    "decrease_factor": "adapt_decrease_factor",
    "adapt_decrease_factor": "adapt_decrease_factor",
    "start_offset": "start_offset",
    "traffic_class": "traffic_class",
    "latency_sensitive": "latency_sensitive",
}
ADAPTIVE_SUBKEYS = set(ADAPTIVE_SUBKEY_TO_FIELD)
CHIPLET_SWEEP_PARAMETERS = {
    "interconnect.link_delay",
    "interconnect.link_bandwidth",
    "interconnect.req_queue_size",
    "interconnect.resp_queue_size",
}


def is_valid_sweep_parameter(param):
    if not isinstance(param, str):
        return False
    if param in SWEEP_PARAMETERS:
        return True
    return INITIATOR_SWEEP_RE.match(param) is not None


def load(path):
    with open(path, encoding="utf-8") as f:
        value = json.load(f)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value): return None
    if isinstance(value, dict): return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, list): return [finite_json(v) for v in value]
    return value


def config_id(config):
    return hashlib.sha256(("crossbar-config-v1\n" + canonical(config)).encode()).hexdigest()[:16]


def resolved_inputs(manifest):
    """Return only behavior inputs; paths/provenance are deliberately excluded."""
    result = json.loads(canonical(manifest))
    has_custom_system = "system" in result or result.get("configuration") == "custom"
    if has_custom_system:
        if result.get("architecture") == "chiplet":
            raise ValueError("architecture=chiplet is unsupported/not implemented")
        if "system" not in result:
            raise ValueError("configuration='custom' requires a 'system' specification")
        result.setdefault("configuration", "custom")
        if result["configuration"] not in ("config_a", "custom"):
            raise ValueError(f"unsupported configuration: {result['configuration']}")
        result.setdefault("workload", {"type": "synthetic"})
        result.setdefault("memory", "simple")
        result.setdefault("mem_size", "16MiB")
        result.setdefault("simple_latency", "30ns")
        result.setdefault("simple_bandwidth", "12.8GiB/s")
        result.setdefault("sys_clock", "1GHz")
        result.setdefault("cache_line_size", 64)
        result.setdefault("timeout", "10ms")
        result.setdefault("num_blocks", 20)
        result["system"] = normalize_system_spec(
            result,
            cache_line_size=result["cache_line_size"],
            mem_size_bytes=parse_memory_size_bytes(result["mem_size"]),
            memory_type=result["memory"],
        )
        has_links = bool(result["system"]["links"])
        default_arch = "chiplet_custom" if has_links else "crossbar"
        architecture = result.setdefault("architecture", default_arch)
        if architecture not in ("crossbar", "chiplet_naive", "chiplet_custom", "custom"):
            raise ValueError(f"unsupported architecture: {architecture}")
        if architecture == "chiplet_naive":
            default_conn = "chiplet_naive"
        elif architecture == "chiplet_custom" or (has_links and architecture != "custom"):
            default_conn = "chiplet_custom"
        elif architecture == "custom":
            default_conn = "custom"
        else:
            default_conn = "xbar"
        result.setdefault("connection", default_conn)
        if (result["connection"] == "chiplet_naive") != (architecture == "chiplet_naive"):
            raise ValueError("chiplet_naive requires matching architecture and connection")
        if has_links and result["connection"] == "xbar":
            raise ValueError("multi-chiplet system with links cannot use connection='xbar'")
        result.setdefault("interconnect", {})
        interconnect_defaults = {"width": 16, "frontend_latency": 1, "forward_latency": 1,
                                 "response_latency": 1}
        if architecture == "chiplet_naive":
            interconnect_defaults.update(CHIPLET_INTERCONNECT_DEFAULTS)
        result["interconnect"] = {**interconnect_defaults, **result["interconnect"]}
        if architecture == "chiplet_naive":
            flow_control = result["interconnect"].get("flow_control")
            if flow_control != "none":
                raise ValueError(
                    f"unsupported chiplet_naive flow_control: {flow_control!r} "
                    "(only 'none' is implemented)"
                )
        result.setdefault("initiators", {})
        result["measurement_policy"] = "workload_window_v1"
        if "qos_contracts" in result:
            raw_contracts = result["qos_contracts"]
            if raw_contracts is None or raw_contracts == []:
                del result["qos_contracts"]
            else:
                result["qos_contracts"] = validate_qos_contracts(raw_contracts)
        _validate_resolved_initiators(result)
        return result

    architecture=result.setdefault("architecture","crossbar")
    if architecture == "chiplet":
        raise ValueError("architecture=chiplet is unsupported/not implemented")
    if architecture not in ("crossbar", "chiplet_naive"):
        raise ValueError(f"unsupported architecture: {architecture}")
    result.setdefault("configuration", "config_a")
    result.setdefault("workload", {"type": "synthetic"})
    result.setdefault("memory", "simple")
    connection = "chiplet_naive" if architecture == "chiplet_naive" else "xbar"
    result.setdefault("connection", connection)
    if (result["connection"] == "chiplet_naive") != (architecture == "chiplet_naive"):
        raise ValueError("chiplet_naive requires matching architecture and connection")
    result.setdefault("mem_size", "16MiB")
    result.setdefault("simple_latency", "30ns")
    result.setdefault("simple_bandwidth", "12.8GiB/s")
    result.setdefault("sys_clock", "1GHz")
    result.setdefault("cache_line_size", 64)
    result.setdefault("timeout", "10ms")
    result.setdefault("interconnect", {})
    interconnect_defaults = {"width": 16, "frontend_latency": 1, "forward_latency": 1,
                             "response_latency": 1}
    if architecture == "chiplet_naive":
        interconnect_defaults.update(CHIPLET_INTERCONNECT_DEFAULTS)
    result["interconnect"] = {**interconnect_defaults, **result["interconnect"]}
    if architecture == "chiplet_naive":
        flow_control = result["interconnect"].get("flow_control")
        if flow_control != "none":
            raise ValueError(f"unsupported chiplet_naive flow_control: {flow_control!r} (only 'none' is implemented)")
    result.setdefault("initiators", {})
    result.setdefault("num_blocks", 20)
    result["measurement_policy"] = "workload_window_v1"
    if "qos_contracts" in result:
        raw_contracts = result["qos_contracts"]
        if raw_contracts is None or raw_contracts == []:
            del result["qos_contracts"]
        else:
            result["qos_contracts"] = validate_qos_contracts(raw_contracts)
    _validate_resolved_initiators(result)
    return result


def _validate_resolved_initiators(config):
    if "system" in config:
        from system_builder import profiles_from_system_spec
        profiles = profiles_from_system_spec(config["system"])
        links_by_src = {
            lnk["src"] for lnk in config["system"].get("links", [])
        }
        mem_chiplet = config["system"].get("memory_chiplet")
        for iid, profile in profiles.items():
            chiplet = config["system"]["initiators"][iid]["chiplet"]
            if (
                profile.adapt_mode != "none"
                and profile.adapt_signal == "link_occupancy"
                and (chiplet == mem_chiplet or chiplet not in links_by_src)
            ):
                raise ValueError(
                    f"{iid}: adapt_signal='link_occupancy' requires an outgoing ChipletLink from chiplet {chiplet!r}"
                )
        return

    initiators = config.get("initiators", {})
    if not isinstance(initiators, dict):
        raise ValueError("initiators must be a JSON object")
    if str(HERE / "src/experiments/heterogeneous_architecture") not in sys.path:
        sys.path.insert(0, str(HERE / "src/experiments/heterogeneous_architecture"))
    from workloads import resolve_profiles

    workload = config.get("workload", {"type": "synthetic"})
    if isinstance(workload, str):
        workload = {"type": workload}
    if not isinstance(workload, dict):
        raise ValueError("workload must be a string or JSON object")
    role_overrides = {
        role: {k: v for k, v in dict(opts).items() if k != "num_blocks"}
        for role, opts in initiators.items()
        if isinstance(opts, dict)
    }
    if any(not isinstance(v, dict) for v in initiators.values()):
        raise ValueError("initiator overrides must be JSON objects")
    size = workload.get("size", "default")
    preset = None if size in (None, "", "default") else size
    profiles = resolve_profiles(
        workload=workload.get("type", "synthetic"),
        kernel=workload.get("kernel"),
        initiators=role_overrides,
        preset=preset,
    )
    connection = config.get("connection", "xbar")
    for name, profile in profiles.items():
        if (
            profile.adapt_mode != "none"
            and profile.adapt_signal == "link_occupancy"
            and connection != "chiplet_naive"
        ):
            raise ValueError(
                f"{name}: adapt_signal='link_occupancy' requires connection='chiplet_naive'"
            )


def git_revision(repo):
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_identity():
    h = hashlib.sha256()
    for path in SOURCE_FILES:
        h.update(str(path.relative_to(HERE)).encode()); h.update(b"\0")
        if path.exists(): h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def run_identity(gem5):
    binary = pathlib.Path(gem5).resolve()
    return {
        "source_revision": git_revision(HERE),
        "gem5_revision": git_revision(GEM5_ROOT),
        "source_code_sha256": source_identity(),
        "gem5_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
    }


def reusable_results(root, identity, configuration_ids):
    matches = {}
    for path in sorted(root.rglob("results.json")):
        try:
            result = load(path)
            cid = result.get("configuration_id")
            if cid not in configuration_ids or result.get("simulation_passed") is not True:
                continue
            provenance = load(path.with_name("provenance.json"))
        except (OSError, ValueError):
            continue
        if all(provenance.get(key) == value for key, value in identity.items()):
            matches[cid] = (path, result)
    return matches


def _coerce_link_metric(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if key in INTERCONNECT_INT_METRICS and float(value).is_integer():
        return int(value)
    return float(value)


def extract_interconnect_metrics(out):
    """Extract ChipletLink telemetry from optional JSON summary or gem5 stats.txt."""
    metrics = {}
    for name in ("chiplet_link_summary.json", "interconnect_summary.json"):
        summary_path = out / name
        if not summary_path.is_file():
            continue
        try:
            payload = load(summary_path)
        except (OSError, ValueError):
            continue
        containers = [payload]
        for section in ("interconnect_metrics", "metrics", "stats"):
            if isinstance(payload.get(section), dict):
                containers.append(payload[section])
        for canonical_key, aliases in INTERCONNECT_STAT_ALIASES.items():
            for container in containers:
                for alias in aliases:
                    if alias in container:
                        coerced = _coerce_link_metric(canonical_key, container[alias])
                        if coerced is not None:
                            metrics[canonical_key] = coerced
                            break
                if canonical_key in metrics:
                    break

    stats_path = out / "stats.txt"
    if not stats_path.is_file():
        return metrics
    try:
        text = stats_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return metrics
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    section = blocks[-1] if blocks else text
    alias_to_key = {
        alias.lower(): canonical_key
        for canonical_key, aliases in INTERCONNECT_STAT_ALIASES.items()
        for alias in aliases
    }
    INTERCONNECT_SUM_METRICS = {
        "packets_traversed",
        "req_queue_full_stalls",
        "resp_queue_full_stalls",
        "retry_requests_sent",
    }
    INTERCONNECT_MAX_METRICS = {
        "peak_req_queue_occupancy",
        "peak_resp_queue_occupancy",
    }
    prepopulated_keys = set(metrics)
    best_priority = {}
    per_object_stats = {}
    stat_re = re.compile(r"^(\S+)\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\b")
    for line in section.splitlines():
        match = stat_re.match(line.strip())
        if not match:
            continue
        stat_name, raw_value = match.group(1), match.group(2)
        leaf = stat_name.rsplit(".", 1)[-1].lower()
        canonical_key = alias_to_key.get(leaf)
        if canonical_key is None or canonical_key in prepopulated_keys:
            continue
        lower_path = stat_name.lower()
        priority = 2 if ("chiplet" in lower_path or "link" in lower_path) else 1
        try:
            parsed = float(raw_value)
        except ValueError:
            continue
        coerced = _coerce_link_metric(canonical_key, parsed)
        if coerced is None:
            continue
        obj_prefix = stat_name.rsplit(".", 1)[0] if "." in stat_name else ""
        prev_prio = best_priority.get(canonical_key, 0)
        if priority > prev_prio:
            best_priority[canonical_key] = priority
            for obj_map in per_object_stats.values():
                obj_map.pop(canonical_key, None)
            per_object_stats.setdefault(obj_prefix, {})[canonical_key] = coerced
        elif priority == prev_prio:
            per_object_stats.setdefault(obj_prefix, {})[canonical_key] = coerced

    for canonical_key in INTERCONNECT_SUM_METRICS:
        if canonical_key in prepopulated_keys:
            continue
        vals = [
            obj_map[canonical_key]
            for obj_map in per_object_stats.values()
            if canonical_key in obj_map
        ]
        if vals:
            metrics[canonical_key] = _coerce_link_metric(canonical_key, sum(vals))

    for canonical_key in INTERCONNECT_MAX_METRICS:
        if canonical_key in prepopulated_keys:
            continue
        vals = [
            obj_map[canonical_key]
            for obj_map in per_object_stats.values()
            if canonical_key in obj_map
        ]
        if vals:
            metrics[canonical_key] = _coerce_link_metric(canonical_key, max(vals))

    if "mean_link_traversal_ticks" not in prepopulated_keys:
        weighted_sum = 0.0
        total_packets = 0.0
        unweighted_vals = []
        for obj_map in per_object_stats.values():
            if "mean_link_traversal_ticks" not in obj_map:
                continue
            mean_val = float(obj_map["mean_link_traversal_ticks"])
            unweighted_vals.append(mean_val)
            pkts = obj_map.get("packets_traversed")
            if isinstance(pkts, (int, float)) and pkts > 0:
                weighted_sum += pkts * mean_val
                total_packets += pkts
        if total_packets > 0:
            metrics["mean_link_traversal_ticks"] = weighted_sum / total_packets
        elif unweighted_vals:
            metrics["mean_link_traversal_ticks"] = sum(unweighted_vals) / len(unweighted_vals)
    return metrics


def run_one(manifest, gem5, out, timeout, *, identity=None):
    identity = run_identity(gem5) if identity is None else identity
    out.mkdir(parents=True, exist_ok=False)
    config = resolved_inputs(manifest)
    cid = config_id(config)
    manifest_path = out / "input_manifest.json"
    manifest_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    cmd = [str(pathlib.Path(gem5).resolve()), f"--outdir={out.resolve()}", str(SIM),
           f"--config={manifest_path.resolve()}", f"--summary={out.resolve() / 'dsp_summary.json'}",
           f"--metrics-json={out.resolve() / 'memory_metrics.json'}",
           f"--metrics-csv={out.resolve() / 'memory_metrics.csv'}"]
    start = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=timeout)
        code = proc.returncode
        output = proc.stdout
    except subprocess.TimeoutExpired as exc:
        timed_out, code = True, 124
        output = (exc.stdout or "")
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        output += f"\nWall timeout after {timeout} seconds\n"
    elapsed = time.monotonic() - start
    (out / "run.log").write_text(output, encoding="utf-8")
    gem5_path = pathlib.Path(gem5).resolve()
    provenance = {"schema_version": SCHEMA, "run_id": out.name, "configuration_id": cid,
                  "command": cmd, "cwd": str(HERE), "wall_seconds": elapsed,
                  "wall_timeout": timed_out, "exit_code": code,
                  **identity, "gem5_binary": str(gem5_path),
                  "host": platform.platform(), "python": sys.version}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    expected_roles = (
        tuple(config["system"]["initiators"].keys())
        if "system" in config
        else ("dsp", "npu", "mcu")
    )
    summaries = {}
    for role in expected_roles:
        p = out / f"{role}_summary.json"
        if p.exists():
            summaries[role] = load(p)
    complete = (code == 0 and len(summaries) == len(expected_roles) and
                all(s.get("verification_passed") == 1 and
                    s.get("requests", {}).get("accepted") == s.get("requests", {}).get("completed")
                    for s in summaries.values()))
    agg = {"requests": {}, "payload": {}}
    for summary in summaries.values():
        for section in agg:
            for key, value in summary.get(section, {}).items():
                if section == "payload" and key.endswith("bandwidth_Bps"):
                    continue
                if isinstance(value, (int, float)) and math.isfinite(value):
                    agg[section][key] = agg[section].get(key, 0) + value
    ticks = max((s.get("measurement", {}).get("elapsed_ticks", 0) for s in summaries.values()), default=0)
    payload_bytes = agg["payload"].get("bytes_read", 0) + agg["payload"].get("bytes_written", 0)
    tick_match = re.search(r"Global frequency set at ([0-9.eE+-]+) ticks per second", output)
    ticks_per_second = float(tick_match.group(1)) if tick_match else None
    complete = (complete and ticks > 0 and ticks_per_second is not None and ticks_per_second > 0
                and "bytes_read" in agg["payload"] and "bytes_written" in agg["payload"]
                and all(math.isfinite(s.get("latency_ticks", {}).get(k, float("nan")))
                        for s in summaries.values() for k in ("mean_read", "mean_write")))
    latency_ticks = []
    for role, summary in summaries.items():
        for kind, count_key in (("read", "work_reads_completed"), ("write", "work_writes_completed")):
            count = summary.get("requests", {}).get(count_key, 0)
            mean = summary.get("latency_ticks", {}).get("mean_" + kind)
            if count and mean is not None:
                latency_ticks.extend([mean] * count)
    final_outstanding = {r: s.get("requests", {}).get("accepted", 0) - s.get("requests", {}).get("completed", 0)
                         for r, s in summaries.items()}
    memory_metrics_path=out/"memory_metrics.json"
    memory_systems=finite_json(load(memory_metrics_path).get("memory_systems",{})) if memory_metrics_path.exists() else {}
    interconnect_metrics = extract_interconnect_metrics(out)
    fairness = finite_json(compute_fairness_metrics(summaries, ticks_per_second))
    result = {"schema_version": SCHEMA, "run_id": out.name, "configuration_id": cid,
              "configuration": config, "architecture": config["architecture"],
              "workload_id": config.get("workload", {}).get("type", "synthetic"),
              "backend_id": config.get("memory", "simple"), "wall_seconds": elapsed,
              "seed": {role: summary.get("parameters", {}).get("payload_seed")
                      for role, summary in summaries.items()},
              "provenance_path": str((out / "provenance.json").resolve()), "raw_paths": {"stats": "stats.txt", "config_ini": "config.ini",
              "config_json": "config.json", "log": "run.log"}, "exit_status": code,
              "exit_reason": next((line.partition("cause=")[2] for line in output.splitlines() if "DSP prototype exit:" in line), None),
              "native_verification": {r: s.get("verification_passed") for r, s in summaries.items()},
              "simulation_passed": complete, "regression_status": "not_baselined",
              "initiators": summaries, "memory_systems": memory_systems,
              "interconnect_metrics": interconnect_metrics,
              "fairness": fairness,
              "aggregate": {"requests": agg["requests"], "payload": agg["payload"],
              "completion_ticks": ticks, "tick_frequency_hz": ticks_per_second,
              "duration_seconds": ticks / ticks_per_second if ticks and ticks_per_second else None,
              "throughput_GBps": payload_bytes * ticks_per_second / ticks / 1e9 if ticks and ticks_per_second else None,
              "mean_latency_ticks": sum(latency_ticks) / len(latency_ticks) if latency_ticks else None,
              "final_outstanding": final_outstanding,
              "measurement_window": "existing workload window: first accepted work read through final work write response; excludes initialization and verification"},
              "units": {"payload": "bytes", "throughput_GBps": "decimal GB/s", "latency": "ticks"},
              "metrics_missing": {"generated_request_count": "generator does not expose an independent generated count"}}
    if "qos_contracts" in config:
        if summaries and ticks_per_second and ticks_per_second > 0:
            try:
                manifest_initiators = (
                    config["system"]["initiators"]
                    if "system" in config
                    else config.get("initiators")
                )
                qos_report = evaluate_qos_contracts(
                    config["qos_contracts"],
                    summaries,
                    ticks_per_second,
                    manifest_initiators=manifest_initiators,
                )
            except ValueError as exc:
                qos_report = _failed_qos_report(config["qos_contracts"], str(exc))
        else:
            qos_report = _failed_qos_report(
                config["qos_contracts"],
                "simulation did not produce complete initiator summaries or tick frequency",
            )
        result["qos"] = qos_report
        result["qos_passed"] = False if qos_report["hard_failed"] else bool(qos_report["qos_passed"])
    (out / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def _failed_qos_report(contracts, reason):
    hard_n = sum(1 for c in contracts if c.get("mode") == "hard")
    soft_n = sum(1 for c in contracts if c.get("mode") == "soft")
    be_n = sum(1 for c in contracts if c.get("mode") == "best_effort")
    return {
        "contracts_evaluated": 0,
        "qos_passed": False if hard_n > 0 else False,
        "hard_failed": hard_n > 0,
        "soft_failed": soft_n > 0,
        "hard_failure_count": hard_n,
        "soft_failure_count": soft_n,
        "best_effort_miss_count": be_n,
        "results": [],
        "error": reason,
    }


def compare(reference, actual):
    errors = []
    if reference.get("configuration_id") != actual.get("configuration_id"):
        errors.append(("configuration_id", reference.get("configuration_id"), actual.get("configuration_id")))
    rp = load(pathlib.Path(reference["provenance_path"])) if isinstance(reference.get("provenance_path"), str) and pathlib.Path(reference["provenance_path"]).exists() else None
    ap = load(pathlib.Path(actual["provenance_path"])) if isinstance(actual.get("provenance_path"), str) and pathlib.Path(actual["provenance_path"]).exists() else None
    if rp and ap:
        rbuild = rp.get("gem5_revision") or rp.get("gem5_commit")
        abuild = ap.get("gem5_revision") or ap.get("gem5_commit")
        if rbuild != abuild:
            errors.append(("gem5_revision", rbuild, abuild))
        if rp.get("gem5_binary_sha256") and ap.get("gem5_binary_sha256") and rp["gem5_binary_sha256"] != ap["gem5_binary_sha256"]:
            errors.append(("gem5_binary_sha256", rp["gem5_binary_sha256"], ap["gem5_binary_sha256"]))
    diffs = []
    def check(path, a, b, exact=False, unit=""):
        if a is None or b is None or not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or not math.isfinite(a) or not math.isfinite(b):
            diffs.append({"metric": path, "reference": a, "actual": b, "status": "FAIL", "reason": "missing or non-finite required metric"}); return
        atol = (POLICY["atol_ns"] if unit == "ns" else
                POLICY["atol_GBps"] if unit == "GB/s" else
                POLICY["atol_GBps"] * 1e9 if unit == "B/s" else 0)
        tolerance = 0 if exact else atol + POLICY["rtol"] * abs(a)
        delta = abs(b-a)
        diffs.append({"metric": path, "reference": a, "actual": b, "absolute_change": delta,
                      "relative_change": delta / abs(a) if a else (0 if delta == 0 else None),
                      "tolerance": tolerance, "status": "PASS" if delta <= tolerance else "FAIL"})
    if reference.get("simulation_passed") is not True or actual.get("simulation_passed") is not True:
        errors.append(("simulation_passed", reference.get("simulation_passed"), actual.get("simulation_passed")))
    if reference.get("seed") != actual.get("seed"):
        errors.append(("seed", reference.get("seed"), actual.get("seed")))
    def walk_native(obj, path="", unit=""):
        if isinstance(obj, dict):
            if "supported" in obj:
                yield path+".supported", obj.get("supported"), "status", ""
                if obj.get("supported") and obj.get("value") is not None:
                    yield from walk_native(obj["value"], path+".value", obj.get("unit", ""))
                return
            for k,v in obj.items(): yield from walk_native(v, f"{path}.{k}" if path else k, unit)
        elif isinstance(obj, list):
            for i,v in enumerate(obj): yield from walk_native(v,f"{path}[{i}]",unit)
        elif isinstance(obj,(int,float)) or obj is None:
            yield path,obj,"value",unit
    rnative, anative = dict((p,(v,k,u)) for p,v,k,u in walk_native(reference.get("memory_systems",{}))), dict((p,(v,k,u)) for p,v,k,u in walk_native(actual.get("memory_systems",{})))
    if set(rnative) != set(anative): errors.append(("memory_system_metrics", sorted(rnative), sorted(anative)))
    for path in sorted(set(rnative)&set(anative)):
        rv,rkind,runit=rnative[path]; av,akind,aunit=anative[path]
        if rkind == "status" or akind == "status":
            if rv != av: errors.append(("memory."+path,rv,av))
        elif rv is not None or av is not None:
            if isinstance(rv,(int,float)) and isinstance(av,(int,float)):
                unit=runit or aunit
                check("memory."+path,rv,av,exact=isinstance(rv,int) and isinstance(av,int),unit=unit)
            elif rv != av:
                errors.append(("memory."+path,rv,av))
    expected_roles = (
        tuple(reference.get("configuration", {}).get("system", {}).get("initiators", {}).keys())
        or ("dsp", "npu", "mcu")
    )
    for role in expected_roles:
        rs, ac = reference.get("initiators", {}).get(role), actual.get("initiators", {}).get(role)
        if not rs or not ac:
            errors.append((f"initiators.{role}", bool(rs), bool(ac))); continue
        for section in ("requests", "payload"):
            for metric, value in rs.get(section, {}).items():
                if isinstance(value, (int, float)):
                    actual_value = ac.get(section, {}).get(metric)
                    check(f"{role}.{section}.{metric}", value, actual_value,
                          exact=isinstance(value, int) and isinstance(actual_value, int),
                          unit="GB/s" if metric.endswith("GBps") else "B/s" if metric.endswith("Bps") else "")
        for metric in ("elapsed_ticks",):
            check(f"{role}.measurement.{metric}", rs.get("measurement", {}).get(metric), ac.get("measurement", {}).get(metric), exact=True)
        for metric in ("mean_read", "mean_write", "max_read", "max_write"):
            rvalue, avalue = rs.get("latency_ticks", {}).get(metric), ac.get("latency_ticks", {}).get(metric)
            rhz = reference.get("aggregate", {}).get("tick_frequency_hz")
            ahz = actual.get("aggregate", {}).get("tick_frequency_hz")
            if rvalue is not None and avalue is not None and rhz and ahz:
                r_ns, a_ns = rvalue / rhz * 1e9, avalue / ahz * 1e9
                check(f"{role}.latency_ns.{metric}", r_ns, a_ns,
                      exact=isinstance(rvalue, int) and isinstance(avalue, int))
            else:
                check(f"{role}.latency_ns.{metric}", None, None)
        rfinal = rs.get("requests", {}).get("accepted", 0) - rs.get("requests", {}).get("completed", 0)
        afinal = ac.get("requests", {}).get("accepted", 0) - ac.get("requests", {}).get("completed", 0)
        check(f"{role}.final_outstanding", rfinal, afinal, exact=True)
        if rs.get("verification_passed") != ac.get("verification_passed"):
            errors.append((f"{role}.verification_passed", rs.get("verification_passed"), ac.get("verification_passed")))
    return {"policy": POLICY, "comparison_errors": errors, "metrics": diffs,
            "passed": not errors and all(d["status"] == "PASS" for d in diffs)}


def nominal_sweep_value(base, parameter):
    if not is_valid_sweep_parameter(parameter):
        raise ValueError(f"unsupported sweep parameter: {parameter}")
    if parameter == "memory":
        return base["memory"]
    if parameter == "workload.size":
        workload = base.get("workload", {})
        if isinstance(workload, dict):
            return workload.get("size", "default")
        return "default"
    match = INITIATOR_SWEEP_RE.match(parameter)
    if match:
        init_id, field = match.group(1), match.group(2)
        if parameter.startswith("system."):
            init_cfg = base.get("system", {}).get("initiators", {}).get(init_id, {})
        else:
            init_cfg = base.get("initiators", {}).get(init_id, {})
        if isinstance(init_cfg, dict) and field in init_cfg:
            return init_cfg[field]
        if field == "num_blocks":
            return base.get("num_blocks", 20)
        extra_defaults = {
            "min_outstanding": 1,
            "adapt_mode": "none",
            "adapt_signal": "combined",
            "adapt_interval": "500ns",
            "adapt_high_threshold": 0.25,
            "adapt_low_threshold": 0.05,
            "adapt_step_up": 1,
            "adapt_step_down": 1,
            "adapt_decrease_factor": 0.5,
            "latency_sensitive": False,
            "traffic_class": "best_effort",
        }
        defaults = {**GENERIC_INITIATOR_DEFAULTS, **extra_defaults, **INITIATOR_NOMINAL_DEFAULTS.get(init_id, {})}
        return defaults[field]
    if parameter.startswith("interconnect."):
        field = parameter.split(".", 1)[1]
        return base["interconnect"][field]
    raise ValueError(f"unsupported sweep parameter: {parameter}")


def validate_sweep_value(parameter, value):
    if not is_valid_sweep_parameter(parameter):
        raise ValueError(f"unsupported sweep parameter: {parameter}")
    match = INITIATOR_SWEEP_RE.match(parameter)
    if match:
        field = match.group(2)
        if field in INITIATOR_POSITIVE_INT_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{parameter} values must be positive integers")
        elif field in INITIATOR_NONNEG_INT_FIELDS:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{parameter} values must be non-negative integers")
        elif field in INITIATOR_LATENCY_FIELDS:
            if not isinstance(value, str) or not LATENCY_RE.match(value.strip()):
                raise ValueError(f"{parameter} values must be latency strings like '5ns'")
        elif field in INITIATOR_BOOL_FIELDS:
            if not isinstance(value, bool):
                raise ValueError(f"{parameter} values must be booleans")
        elif field in INITIATOR_STRING_FIELDS:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{parameter} values must be non-empty strings")
        elif field in INITIATOR_FLOAT_FIELDS:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{parameter} values must be finite numbers")
            if field == "adapt_decrease_factor" and not (0.0 < float(value) < 1.0):
                raise ValueError(f"{parameter} values must be strictly between 0 and 1")
            if field in ("adapt_high_threshold", "adapt_low_threshold") and float(value) < 0.0:
                raise ValueError(f"{parameter} values must be non-negative")
        elif field in INITIATOR_ADAPT_MODE_FIELDS:
            if not isinstance(value, str) or value not in ("none", "aimd", "hysteresis"):
                raise ValueError(f"{parameter} values must be none, aimd, or hysteresis")
        elif field in INITIATOR_ADAPT_SIGNAL_FIELDS:
            if not isinstance(value, str) or value not in (
                "retry_rate", "latency_ratio", "peer_latency", "link_occupancy", "combined"
            ):
                raise ValueError(f"invalid {parameter} value: {value!r}")
        return
    if parameter in ("interconnect.width", "interconnect.req_queue_size", "interconnect.resp_queue_size"):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{parameter} values must be positive integers")
    elif parameter == "initiators.npu.adapt_mode":
        if not isinstance(value, str) or value not in ("none", "aimd", "hysteresis"):
            raise ValueError(f"{parameter} values must be none, aimd, or hysteresis")
    elif parameter == "initiators.npu.adapt_signal":
        if not isinstance(value, str) or value not in (
            "retry_rate", "latency_ratio", "peer_latency", "link_occupancy", "combined"
        ):
            raise ValueError(f"invalid {parameter} value: {value!r}")
    elif parameter == "interconnect.link_delay":
        if not isinstance(value, str) or not LATENCY_RE.match(value.strip()):
            raise ValueError(f"{parameter} values must be latency strings like '5ns'")
    elif parameter == "interconnect.link_bandwidth":
        if not isinstance(value, str) or not BANDWIDTH_RE.match(value.strip()):
            raise ValueError(f"{parameter} values must be bandwidth strings like '16GiB/s'")
    elif parameter == "memory":
        if not isinstance(value, str) or value not in MEMORY_TARGETS:
            raise ValueError(f"memory values must be one of {', '.join(MEMORY_TARGETS)}")
    elif parameter == "workload.size":
        if not isinstance(value, str) or value not in WORKLOAD_SIZES:
            raise ValueError(f"workload.size values must be one of {', '.join(WORKLOAD_SIZES)}")
    else:
        raise ValueError(f"unsupported sweep parameter: {parameter}")


def set_dotted(obj, key, value):
    if key == "qos_contracts":
        if value is None or value == []:
            obj.pop("qos_contracts", None)
        else:
            obj["qos_contracts"] = validate_qos_contracts(value)
        return
    if not isinstance(key, str) or not key:
        raise ValueError(f"unsupported sweep parameter: {key}")
    parts = key.split(".")
    if (
        len(parts) >= 3
        and parts[0] == "system"
        and parts[1] == "initiators"
        and INITIATOR_ID_RE.match(parts[2])
    ):
        system_cfg = obj.get("system")
        if not isinstance(system_cfg, dict) or not isinstance(system_cfg.get("initiators"), dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        init_id = parts[2]
        if init_id not in system_cfg["initiators"]:
            raise ValueError(f"unknown system initiator in {key!r}")
        if len(parts) == 3:
            if not isinstance(value, dict):
                raise ValueError(f"{key} override must be a JSON object")
            system_cfg["initiators"][init_id] = value
            return
        init_cfg = system_cfg["initiators"][init_id]
        if not isinstance(init_cfg, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        if len(parts) == 4:
            if parts[3] not in init_cfg and parts[3] not in INITIATOR_OVERRIDE_KEYS and parts[3] not in INITIATOR_SWEEP_FIELDS:
                raise ValueError(f"unsupported sweep parameter: {key}")
            if parts[3] == "adaptive":
                if not isinstance(value, dict):
                    raise ValueError(f"{key} override must be a JSON object")
                for sub_k, sub_v in value.items():
                    if sub_k not in ADAPTIVE_SUBKEY_TO_FIELD:
                        raise ValueError(f"unsupported adaptive subkey {sub_k!r} in {key}")
                    init_cfg[ADAPTIVE_SUBKEY_TO_FIELD[sub_k]] = sub_v
                return
            init_cfg[parts[3]] = value
            return
        if len(parts) == 5 and parts[3] == "adaptive" and parts[4] in ADAPTIVE_SUBKEY_TO_FIELD:
            init_cfg[ADAPTIVE_SUBKEY_TO_FIELD[parts[4]]] = value
            return
        raise ValueError(f"unsupported sweep parameter: {key}")
    if (
        len(parts) in (3, 4)
        and parts[0] == "initiators"
        and INITIATOR_ID_RE.match(parts[1])
        and (
            len(parts) == 4
            or parts[2] in INITIATOR_OVERRIDE_KEYS
            or parts[2] in INITIATOR_SWEEP_FIELDS
        )
    ):
        initiators = obj.setdefault("initiators", {})
        if not isinstance(initiators, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        role_cfg = initiators.setdefault(parts[1], {})
        if not isinstance(role_cfg, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        if len(parts) == 3:
            role_cfg[parts[2]] = value
            return
        if parts[2] != "adaptive" or parts[3] not in ADAPTIVE_SUBKEYS:
            raise ValueError(f"unsupported sweep parameter: {key}")
        adaptive_cfg = role_cfg.setdefault("adaptive", {})
        if not isinstance(adaptive_cfg, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        adaptive_cfg[parts[3]] = value
        return
    if len(parts) == 1:
        if key not in obj:
            raise ValueError(f"unsupported sweep parameter: {key}")
        obj[key] = value
        return
    if len(parts) == 2 and parts[0] == "initiators" and INITIATOR_ID_RE.match(parts[1]):
        if not isinstance(value, dict):
            raise ValueError(f"{key} override must be a JSON object")
        initiators = obj.setdefault("initiators", {})
        if not isinstance(initiators, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        initiators[parts[1]] = value
        return
    match = INITIATOR_SWEEP_RE.match(key)
    if match:
        init_id, field = match.group(1), match.group(2)
        initiators = obj.setdefault("initiators", {})
        if not isinstance(initiators, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        init_cfg = initiators.setdefault(init_id, {})
        if not isinstance(init_cfg, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        init_cfg[field] = value
        return
    if key == "workload.size":
        workload = obj.get("workload")
        if isinstance(workload, str):
            workload = {"type": workload}
            obj["workload"] = workload
        elif workload is None:
            workload = {"type": "synthetic"}
            obj["workload"] = workload
        elif not isinstance(workload, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        workload["size"] = value
        return
    if len(parts) == 2 and parts[0] == "interconnect":
        interconnect = obj.setdefault(
            "interconnect",
            {"width": 16, "frontend_latency": 1, "forward_latency": 1, "response_latency": 1},
        )
        if not isinstance(interconnect, dict):
            raise ValueError(f"unsupported sweep parameter: {key}")
        if key not in SWEEP_PARAMETERS and parts[1] not in interconnect:
            raise ValueError(f"unsupported sweep parameter: {key}")
        interconnect[parts[1]] = value
        return
    raise ValueError(f"unsupported sweep parameter: {key}")


def plan_grid(path):
    suite = load(path)
    raw_manifest = suite["manifest"]
    base = resolved_inputs(
        raw_manifest if isinstance(raw_manifest, dict) else load(path.parent / raw_manifest)
    )
    overrides = suite.get("overrides", {})
    for key, value in overrides.items():
        if is_valid_sweep_parameter(key):
            validate_sweep_value(key, value)
        set_dotted(base, key, value)
    if "system" in base and overrides:
        base = resolved_inputs(base)
    if "qos_contracts" in suite:
        set_dotted(base, "qos_contracts", suite["qos_contracts"])

    axes = suite["axes"]
    if not axes or any(not isinstance(values, list) or not values for values in axes.values()):
        raise ValueError("grid axes must have nonempty value lists")
    for key, values in axes.items():
        if key == "workload":
            if any(not isinstance(v, dict) or "type" not in v for v in values):
                raise ValueError("workload axis values must be JSON objects containing 'type'")
            continue
        if INITIATOR_DICT_AXIS_RE.match(key):
            if any(not isinstance(v, dict) for v in values):
                raise ValueError(f"{key} axis values must be JSON objects")
            continue
        if not is_valid_sweep_parameter(key):
            raise ValueError(f"unsupported sweep parameter: {key}")
        if key in CHIPLET_SWEEP_PARAMETERS and base["architecture"] != "chiplet_naive":
            raise ValueError(f"{key} sweep requires architecture='chiplet_naive'")
        for value in values:
            validate_sweep_value(key, value)
    points = {}
    for combination in itertools.product(*axes.values()):
        candidate = json.loads(canonical(base))
        for key, value in zip(axes, combination):
            set_dotted(candidate, key, value)
        _validate_resolved_initiators(candidate)
        cid = config_id(candidate)
        points[cid] = {"configuration_id": cid, "manifest": candidate}

    if suite.get("crossbar_references"):
        reference_axes = {
            key: values for key, values in axes.items()
            if not key.startswith("interconnect.")
        }
        for combination in itertools.product(*reference_axes.values()):
            reference = json.loads(canonical(base))
            for key, value in zip(reference_axes, combination):
                set_dotted(reference, key, value)
            reference.update(architecture="crossbar", connection="xbar")
            reference["interconnect"] = {
                key: base["interconnect"][key]
                for key in ("width", "frontend_latency", "forward_latency", "response_latency")
            }
            cid = config_id(reference)
            points[cid] = {"configuration_id": cid, "manifest": reference}
    return list(points.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("run", "record-reference", "check"):
        q = sub.add_parser(action); q.add_argument("--manifest", required=True); q.add_argument("--gem5", default=str(DEFAULT_GEM5)); q.add_argument("--output", required=True)
        if action == "check": q.add_argument("--reference", required=True)
        q.add_argument("--timeout", type=float, default=120)
    q = sub.add_parser("sweep"); q.add_argument("--manifest", required=True); q.add_argument("--gem5", default=str(DEFAULT_GEM5)); q.add_argument("--output", required=True); q.add_argument("--parameter", required=True); q.add_argument("--values", required=True); q.add_argument("--dry-run", action="store_true"); q.add_argument("--stop-on-hard-qos", action="store_true"); q.add_argument("--timeout", type=float, default=120)
    q = sub.add_parser("plan-grid", help="Print resolved grid manifests without running gem5")
    q.add_argument("--suite", type=pathlib.Path, required=True)
    q = sub.add_parser("run-grid", help="Run or resume a suite and write its consolidated sweep.csv")
    q.add_argument("--suite", type=pathlib.Path, required=True)
    q.add_argument("--output-root", type=pathlib.Path, required=True)
    q.add_argument("--gem5", type=pathlib.Path, default=DEFAULT_GEM5)
    q.add_argument("--timeout", type=float, default=120)
    q.add_argument("--stop-on-hard-qos", action="store_true")
    q = sub.add_parser("plot-grid", help="Plot Suite A, B, or C results as heatmaps")
    q.add_argument("--suite", type=pathlib.Path, required=True)
    q.add_argument("--results-root", type=pathlib.Path, required=True)
    q.add_argument("--output", type=pathlib.Path, required=True)
    q.add_argument("--metric", action="append", help="Metric to plot (repeat to select multiple)")
    q = sub.add_parser("plot-summary", help="Plot Dec 2 deliverable comparison charts for Suite A, B, or C")
    q.add_argument("--suite", type=pathlib.Path, required=True)
    q.add_argument("--results-root", type=pathlib.Path, required=True)
    q.add_argument("--output", type=pathlib.Path, required=True)
    q = sub.add_parser("plot-excalidraw", help="Generate editable Excalidraw boards (.excalidraw + .png) for Suite A, B, or C")
    q.add_argument("--suite", type=pathlib.Path, required=True)
    q.add_argument("--results-root", type=pathlib.Path, required=True)
    q.add_argument("--output", type=pathlib.Path, required=True)
    q = sub.add_parser("report"); q.add_argument("--results", required=True); q.add_argument("--output", required=True)
    q = sub.add_parser("resume"); q.add_argument("--manifest", required=True); q.add_argument("--gem5", default=str(DEFAULT_GEM5)); q.add_argument("--output-root", required=True); q.add_argument("--timeout", type=float, default=120); q.add_argument("--stop-on-hard-qos", action="store_true")
    q = sub.add_parser("regression"); q.add_argument("--suite", required=True); q.add_argument("--gem5", default=str(DEFAULT_GEM5)); q.add_argument("--output-root", required=True); q.add_argument("--timeout", type=float, default=120)
    args = p.parse_args()
    if args.action == "plan-grid":
        points = plan_grid(args.suite)
        print(json.dumps({"count": len(points), "points": points}, indent=2))
        return 0
    if args.action == "run-grid":
        return run_grid(args.suite, args.gem5, args.output_root, args.timeout, stop_on_hard_qos=args.stop_on_hard_qos)
    if args.action == "plot-grid":
        plot_grid(args.suite, args.results_root, args.output, args.metric)
        return 0
    if args.action == "plot-summary":
        plot_summary(args.suite, args.results_root, args.output)
        return 0
    if args.action == "plot-excalidraw":
        plot_excalidraw(args.suite, args.results_root, args.output)
        return 0
    if args.action in ("run", "record-reference", "check"):
        result = run_one(load(args.manifest), args.gem5, pathlib.Path(args.output), args.timeout)
        if args.action == "record-reference":
            result["regression_status"] = "reference"
            (pathlib.Path(args.output) / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            target = pathlib.Path(args.output).with_name(pathlib.Path(args.output).name + "-reference.json")
            target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"); print(target)
            return 0 if result["simulation_passed"] else 1
        if args.action == "check":
            ref = load(args.reference); diff = compare(ref, result); dest = pathlib.Path(args.output) / "regression.json"
            result["regression_status"] = "regression_passed" if diff["passed"] else "regression_failed"
            (pathlib.Path(args.output) / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
            dest.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
            failed = sum(item["status"] != "PASS" for item in diff["metrics"])
            print(f"regression {'PASS' if diff['passed'] else 'FAIL'}: {len(diff['metrics'])-failed}/{len(diff['metrics'])} metrics passed; {len(diff['comparison_errors'])} compatibility errors; report={dest}")
            return 0 if diff["passed"] else 1
        summary = {"configuration_id": result["configuration_id"], "simulation_passed": result["simulation_passed"], "output": args.output}
        if "qos_passed" in result:
            summary["qos_passed"] = result["qos_passed"]
        print(json.dumps(summary, indent=2))
        return 0 if (result["simulation_passed"] and result.get("qos_passed", True)) else 1
    if args.action == "sweep":
        return run_sweep(
            args.manifest, args.gem5, args.output, args.parameter, args.values,
            args.timeout, dry_run=args.dry_run, stop_on_hard_qos=args.stop_on_hard_qos,
        )
    if args.action == "report":
        paths=[pathlib.Path(x) for x in json.loads(args.results)]; rows=[load(x) for x in paths]
        out=pathlib.Path(args.output); out.mkdir(parents=True,exist_ok=True)
        fields=["run_id","configuration_id","simulation_passed","regression_status","backend_id","throughput_GBps"]
        with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows([{k:r.get(k) for k in fields} for r in rows])
        write_svg(out/"summary.svg",[{"value":r.get("configuration_id"),"simulation_passed":r.get("simulation_passed"),"throughput_GBps":r.get("aggregate",{}).get("throughput_GBps"),"mean_latency_ticks":r.get("aggregate",{}).get("mean_latency_ticks")} for r in rows])
        return 0
    if args.action == "resume":
        return run_resume(
            args.manifest, args.gem5, args.output_root, args.timeout,
            stop_on_hard_qos=args.stop_on_hard_qos,
        )
    if args.action == "regression":
        suite_path=pathlib.Path(args.suite).resolve(); suite=load(suite_path)
        cases=suite.get("cases")
        if not isinstance(cases,list) or not cases: raise ValueError("suite must contain a nonempty cases list")
        root=pathlib.Path(args.output_root); root.mkdir(parents=True,exist_ok=False); reports=[]
        for case in cases:
            name=case["id"]; manifest_path=(suite_path.parent/case["manifest"]).resolve(); ref_path=(suite_path.parent/case["reference"]).resolve()
            result=run_one(load(manifest_path),args.gem5,root/name,args.timeout); diff=compare(load(ref_path),result)
            result["regression_status"]="regression_passed" if diff["passed"] else "regression_failed"
            (root/name/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
            (root/name/"regression.json").write_text(json.dumps(diff,indent=2)+"\n")
            reports.append({"case":name,"configuration_id":result["configuration_id"],"simulation_passed":result["simulation_passed"],"regression_status":result["regression_status"],"failed_metrics":sum(m["status"]!="PASS" for m in diff["metrics"]),"comparison_errors":diff["comparison_errors"],"output":name})
        (root/"regression-suite.json").write_text(json.dumps({"schema_version":SCHEMA,"policy":POLICY,"cases":reports,"passed":all(r["regression_status"]=="regression_passed" for r in reports)},indent=2)+"\n")
        for r in reports: print(f"{r['case']}: {r['regression_status']} ({r['failed_metrics']} failed metrics)")
        return 0 if all(r["regression_status"]=="regression_passed" for r in reports) else 1


def write_svg(path, rows, metric="throughput_GBps", title="Completed payload throughput (decimal GB/s)", x_title="parameter"):
    valid=[r for r in rows if r.get("simulation_passed") and isinstance(r.get(metric),(int,float))]
    width,height=800,420; left,bottom=70,350; top=50; right=770
    vals=[r[metric] for r in valid]; lo=min(vals,default=0); hi=max(vals,default=1); hi=hi if hi>lo else lo+1
    pts=[]
    for i,row in enumerate(valid):
        x=left+(right-left)*(i/(max(1,len(valid)-1))); y=bottom-(bottom-top)*(row[metric]-lo)/(hi-lo); pts.append(f"{x:.1f},{y:.1f}")
    labels="".join(f'<text x="{left+(right-left)*(i/(max(1,len(valid)-1))):.1f}" y="375" text-anchor="middle" font-size="11">{row.get("value",i)}</text>' for i,row in enumerate(valid))
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><text x="400" y="25" text-anchor="middle" font-family="sans-serif">{title}</text><path d="M{left},{top} V{bottom} H{right}" stroke="black" fill="none"/><polyline points="{" ".join(pts)}" fill="none" stroke="#1769aa" stroke-width="2"/>{labels}<text x="18" y="210" transform="rotate(-90 18 210)" font-size="12">{metric}</text><text x="400" y="395" text-anchor="middle" font-size="12">{x_title}</text><text x="400" y="412" text-anchor="middle" font-size="10">Failed/incomplete points excluded; see CSV for status</text></svg>\n',encoding="utf-8")


def write_latency_svg(path, rows, title, x_title):
    roles=("dsp","npu","mcu"); colors=("#1769aa","#d35400","#27823b")
    valid=[r for r in rows if r.get("simulation_passed")]
    vals=[r[f"{role}_mean_latency_ticks"] for r in valid for role in roles if isinstance(r.get(f"{role}_mean_latency_ticks"),(int,float))]
    lo=min(vals,default=0); hi=max(vals,default=1); hi=hi if hi>lo else lo+1
    left,right,top,bottom=70,770,50,350; width,height=800,420; polylines=[]; legends=[]
    for role,color in zip(roles,colors):
        pts=[]
        for i,row in enumerate(valid):
            value=row.get(f"{role}_mean_latency_ticks")
            if not isinstance(value,(int,float)): continue
            x=left+(right-left)*(i/max(1,len(valid)-1)); y=bottom-(bottom-top)*(value-lo)/(hi-lo); pts.append(f"{x:.1f},{y:.1f}")
        polylines.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>')
        legends.append(f'<text x="{90+100*len(legends)}" y="45" fill="{color}" font-size="12">{role}</text>')
    labels="".join(f'<text x="{left+(right-left)*(i/max(1,len(valid)-1)):.1f}" y="375" text-anchor="middle" font-size="11">{r.get("value",i)}</text>' for i,r in enumerate(valid))
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/><text x="400" y="25" text-anchor="middle" font-family="sans-serif">{title}</text>{"".join(legends)}<path d="M{left},{top} V{bottom} H{right}" stroke="black" fill="none"/>{"".join(polylines)}{labels}<text x="18" y="210" transform="rotate(-90 18 210)" font-size="12">ticks</text><text x="400" y="395" text-anchor="middle" font-size="12">{x_title}</text><text x="400" y="412" text-anchor="middle" font-size="10">Failed/incomplete points excluded; see CSV for status</text></svg>\n',encoding="utf-8")


def load_pyplot():
    os.environ.setdefault("MPLCONFIGDIR", str(pathlib.Path(tempfile.gettempdir()) / "rapaf-mplconfig"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError("plotting requires matplotlib in the active Python environment") from exc
    return plt


GRID_METRICS = {
    "aggregate_throughput": "Aggregate payload throughput (GB/s)",
    "wall_seconds": "Wall-clock simulation time (s)",
    "req_queue_full_stalls": "Request queue full stalls (count)",
    "resp_queue_full_stalls": "Response queue full stalls (count)",
    "retry_requests_sent": "Request retries sent (count)",
    "packets_traversed": "Link packets traversed (count)",
    "peak_req_queue_occupancy": "Peak request queue occupancy (packets)",
    "peak_resp_queue_occupancy": "Peak response queue occupancy (packets)",
    "mean_link_traversal_ns": "Mean link traversal time (ns)",
    **{f"{role}_throughput": f"{role.upper()} payload throughput (GB/s)"
       for role in ("dsp", "npu", "mcu")},
    **{f"{role}_{stat}_{direction}_ns": f"{role.upper()} {direction} {stat} latency (ns)"
       for role in ("dsp", "npu", "mcu")
       for stat in ("mean", "p50", "p95", "p99")
       for direction in ("read", "write")},
}


def grid_metric_values(result, path):
    aggregate = result.get("aggregate", {})
    frequency = aggregate.get("tick_frequency_hz")
    ns_per_tick = 1e9 / frequency if isinstance(frequency, (int, float)) and frequency > 0 else None
    wall_seconds = result.get("wall_seconds")
    provenance = path.with_name("provenance.json")
    if wall_seconds is None and provenance.is_file():
        wall_seconds = load(provenance).get("wall_seconds")
    link = result.get("interconnect_metrics") or {}
    values = {
        **link,
        "aggregate_throughput": aggregate.get("throughput_GBps"),
        "wall_seconds": wall_seconds,
    }
    traversal = link.get("mean_link_traversal_ticks")
    if traversal is not None and ns_per_tick is not None:
        values["mean_link_traversal_ns"] = traversal * ns_per_tick
    for role, summary in result.get("initiators", {}).items():
        bandwidth = summary.get("payload", {}).get("bandwidth_Bps")
        if bandwidth is not None:
            values[f"{role}_throughput"] = bandwidth / 1e9
        if ns_per_tick is None:
            continue
        for direction in ("read", "write"):
            if summary.get("requests", {}).get(f"work_{direction}s_completed") == 0:
                continue
            for stat in ("mean", "p50", "p95", "p99"):
                latency = summary.get("latency_ticks", {}).get(f"{stat}_{direction}")
                if latency is not None:
                    values[f"{role}_{stat}_{direction}_ns"] = latency * ns_per_tick
    return {key: value for key, value in values.items()
            if key in GRID_METRICS and type(value) in (int, float) and math.isfinite(value)}


GRID_LINK_FIELDS = (
    "link_delay", "link_bandwidth", "req_queue_size", "resp_queue_size", "flow_control",
)
GRID_QOS_FIELDS = (
    "qos_passed", "hard_failed", "soft_failed",
    "hard_failure_count", "soft_failure_count", "best_effort_miss_count",
)
GRID_ROW_FIELDS = (
    "configuration_id", "architecture", "memory", "workload", "workload_size",
    "npu_max_outstanding", *GRID_LINK_FIELDS, "simulation_passed", *GRID_QOS_FIELDS,
    "exit_status", "reused", "result_path", *GRID_METRICS,
)


def run_sweep(manifest_path, gem5, output, parameter, raw_values, timeout, *,
              dry_run=False, stop_on_hard_qos=False):
    raw_manifest = manifest_path if isinstance(manifest_path, dict) else load(manifest_path)
    base = resolved_inputs(raw_manifest)
    values = raw_values if isinstance(raw_values, list) else json.loads(raw_values)
    if not isinstance(values, list) or not values:
        raise ValueError("--values must be a nonempty JSON list")
    if not is_valid_sweep_parameter(parameter):
        raise ValueError(f"unsupported sweep parameter: {parameter}")
    if parameter in CHIPLET_SWEEP_PARAMETERS and base["architecture"] != "chiplet_naive":
        raise ValueError(f"{parameter} sweep requires architecture='chiplet_naive'")
    values = list(values)
    nominal = nominal_sweep_value(base, parameter)
    if nominal not in values:
        values.append(nominal)
    points = []
    for value in values:
        validate_sweep_value(parameter, value)
        candidate = json.loads(canonical(base))
        set_dotted(candidate, parameter, value)
        _validate_resolved_initiators(candidate)
        cid = config_id(candidate)
        if cid not in [pnt["id"] for pnt in points]:
            points.append({"id": cid, "value": value, "manifest": candidate})
    print(f"{len(points)} unique simulations")
    for point in points:
        print(f"{parameter}={point['value']} id={point['id']}")
    if dry_run:
        return 0
    root = pathlib.Path(output)
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    hard_qos_failures = 0
    stopped_early = False
    for point in points:
        result = run_one(point["manifest"], gem5, root / point["id"], timeout)
        result["sweep_parameter"], result["sweep_value"] = parameter, point["value"]
        (root / point["id"] / "results.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        row = {
            "parameter": parameter,
            "value": point["value"],
            "configuration_id": point["id"],
            "simulation_passed": result["simulation_passed"],
            "regression_status": "not_baselined",
            "throughput_GBps": result["aggregate"]["throughput_GBps"],
            "mean_latency_ticks": result["aggregate"]["mean_latency_ticks"],
            "completion_ticks": result["aggregate"]["completion_ticks"],
            "wall_seconds": result["wall_seconds"],
            "output": point["id"],
        }
        if "qos" in result:
            qos = result["qos"]
            row["qos_passed"] = result.get("qos_passed")
            row["hard_failed"] = qos.get("hard_failed")
            row["soft_failed"] = qos.get("soft_failed")
            row["hard_failure_count"] = qos.get("hard_failure_count")
            row["soft_failure_count"] = qos.get("soft_failure_count")
            row["best_effort_miss_count"] = qos.get("best_effort_miss_count")
            if qos.get("hard_failed") is True:
                hard_qos_failures += 1
        link_metrics = result.get("interconnect_metrics") or {}
        for key in INTERCONNECT_STAT_ALIASES:
            row[key] = link_metrics.get(key)
        for role, summary in result["initiators"].items():
            row[role + "_mean_read_ticks"] = summary.get("latency_ticks", {}).get("mean_read")
            row[role + "_mean_write_ticks"] = summary.get("latency_ticks", {}).get("mean_write")
            counts = summary.get("requests", {})
            read_count = counts.get("work_reads_completed", 0)
            write_count = counts.get("work_writes_completed", 0)
            lat = summary.get("latency_ticks", {})
            total = read_count + write_count
            row[role + "_mean_latency_ticks"] = (
                (read_count * (lat.get("mean_read") or 0) + write_count * (lat.get("mean_write") or 0)) / total
                if total else None
            )
        percentile_roles = (
            tuple(base["system"]["initiators"].keys())
            if "system" in base
            else ("dsp", "npu", "mcu")
        )
        for role in percentile_roles:
            latency = result["initiators"].get(role, {}).get("latency_ticks", {})
            for direction in ("read", "write"):
                for percentile in ("p50", "p95", "p99"):
                    metric = f"{percentile}_{direction}"
                    row[f"{role}_{metric}_ticks"] = latency.get(metric)
        rows.append(row)
        if stop_on_hard_qos and (result.get("qos") or {}).get("hard_failed") is True:
            stopped_early = True
            break

    with (root / "sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    sweep_payload = {
        "schema_version": SCHEMA,
        "parameter": parameter,
        "hard_qos_failures": hard_qos_failures,
        "stopped_on_hard_qos": stopped_early,
        "results": rows,
    }
    (root / "sweep.json").write_text(json.dumps(sweep_payload, indent=2) + "\n", encoding="utf-8")
    memory = base["memory"] + (f", {base['simple_latency']} SimpleMemory" if base["memory"] == "simple" else "")
    fixed = (
        f"{base['architecture']} {base['workload'].get('kernel', base['workload'].get('type', 'synthetic'))} "
        f"DSP/NPU/MCU; {memory}; {base['sys_clock']}; {base['num_blocks']} blocks"
    )
    title = f"Completed payload throughput (decimal GB/s) | {fixed}"
    write_svg(root / "throughput.svg", rows, "throughput_GBps", title, parameter)
    write_latency_svg(root / "mean_latency.svg", rows, f"Per-initiator mean response latency (ticks) | {fixed}", parameter)
    write_raster_plots(root, rows, fixed, parameter)
    return 0 if (all(r["simulation_passed"] for r in rows) and hard_qos_failures == 0 and not stopped_early) else 1


def run_resume(manifest_path, gem5, output_root, timeout, *, stop_on_hard_qos=False):
    loaded = load(manifest_path) if not isinstance(manifest_path, dict) else manifest_path
    if not isinstance(manifest_path, dict) and "manifest" in loaded and "axes" in loaded:
        return run_grid(
            pathlib.Path(manifest_path), pathlib.Path(gem5), pathlib.Path(output_root),
            timeout, stop_on_hard_qos=stop_on_hard_qos,
        )
    config = resolved_inputs(loaded)
    cid = config_id(config)
    root = pathlib.Path(output_root)
    identity = run_identity(gem5)
    matches = reusable_results(root, identity, {cid})
    if cid in matches:
        path, result = matches[cid]
        hard_failed = bool((result.get("qos") or {}).get("hard_failed"))
        print(f"reused successful matching result: {path.parent}")
        return 0 if not hard_failed else 1
    if stop_on_hard_qos and root.exists():
        for res_path in sorted(root.rglob("results.json")):
            try:
                prior = load(res_path)
                prov = load(res_path.with_name("provenance.json"))
            except (OSError, ValueError):
                continue
            if all(prov.get(k) == v for k, v in identity.items()) and (prior.get("qos") or {}).get("hard_failed") is True:
                print(f"stopped on prior hard QoS failure: {res_path.parent}")
                return 1
    root.mkdir(parents=True, exist_ok=True)
    out = root / (cid + "-" + uuid.uuid4().hex[:8])
    result = run_one(config, gem5, out, timeout, identity=identity)
    print(f"created fresh result: {out} (simulation_passed={result['simulation_passed']})")
    return 0 if (result["simulation_passed"] and result.get("qos_passed", True)) else 1


def run_grid(suite, gem5, root, timeout, *, stop_on_hard_qos=False):
    points = plan_grid(suite)
    gem5 = pathlib.Path(gem5)
    root = pathlib.Path(root)
    if not gem5.is_file() or not os.access(gem5, os.X_OK):
        raise ValueError(f"gem5 binary is missing or not executable: {gem5}; pass --gem5 to override")
    identity = run_identity(gem5)
    matches = reusable_results(root, identity, {point["configuration_id"] for point in points})
    rows = []
    hard_qos_failures = 0
    soft_qos_failures = 0
    best_effort_misses = 0
    stopped_early = False
    for index, point in enumerate(points, 1):
        cid, config = point["configuration_id"], point["manifest"]
        reused = cid in matches
        if reused:
            path, result = matches[cid]
        else:
            dest = root / "runs" / f"{cid}-{uuid.uuid4().hex[:8]}"
            result = run_one(config, gem5, dest, timeout, identity=identity)
            path = dest / "results.json"
        passed = result["simulation_passed"]
        qos = result.get("qos")
        hard_failed = bool(qos and qos.get("hard_failed"))
        if hard_failed:
            hard_qos_failures += 1
        if qos and qos.get("soft_failed"):
            soft_qos_failures += 1
        if qos:
            best_effort_misses += int(qos.get("best_effort_miss_count", 0))
        status_label = "reused" if reused else ("passed" if passed else "failed")
        if hard_failed:
            status_label += " (hard-qos-failed)"
        print(f"[{index}/{len(points)}] {cid}: {status_label}", flush=True)
        workload = config["workload"]
        npu_ot = config.get("initiators", {}).get("npu", {}).get("max_outstanding")
        if npu_ot is None:
            npu_ot = result.get("initiators", {}).get("npu", {}).get("parameters", {}).get("max_outstanding")
        metrics = grid_metric_values(result, path) if passed else {"wall_seconds": result["wall_seconds"]}
        qos_fields = {
            "qos_passed": result.get("qos_passed") if qos is not None else None,
            "hard_failed": qos.get("hard_failed") if qos is not None else None,
            "soft_failed": qos.get("soft_failed") if qos is not None else None,
            "hard_failure_count": qos.get("hard_failure_count") if qos is not None else None,
            "soft_failure_count": qos.get("soft_failure_count") if qos is not None else None,
            "best_effort_miss_count": qos.get("best_effort_miss_count") if qos is not None else None,
        }
        rows.append({
            "configuration_id": cid,
            "architecture": config["architecture"],
            "memory": config["memory"],
            "workload": workload.get("kernel", workload["type"]),
            "workload_size": workload.get("size", "default"),
            "npu_max_outstanding": npu_ot,
            **{field: config["interconnect"].get(field) for field in GRID_LINK_FIELDS},
            "simulation_passed": passed,
            **qos_fields,
            "exit_status": result["exit_status"],
            "reused": reused,
            "result_path": str(path.relative_to(root)),
            **metrics,
        })
        if stop_on_hard_qos and hard_failed:
            stopped_early = True
            break

    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "sweep.csv"
    draft = csv_path.with_name(f".sweep-{uuid.uuid4().hex}.csv")
    try:
        with draft.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=GRID_ROW_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        draft.replace(csv_path)
    finally:
        draft.unlink(missing_ok=True)
    passed_count = sum(row["simulation_passed"] for row in rows)
    grid_summary = {
        "schema_version": SCHEMA,
        "suite": str(suite),
        "planned_points": len(points),
        "evaluated_points": len(rows),
        "simulation_passed_count": passed_count,
        "hard_qos_failures": hard_qos_failures,
        "soft_qos_failures": soft_qos_failures,
        "best_effort_misses": best_effort_misses,
        "stopped_on_hard_qos": stopped_early,
    }
    (root / "grid_summary.json").write_text(json.dumps(grid_summary, indent=2) + "\n", encoding="utf-8")
    msg = f"{passed_count}/{len(rows)} simulations passed"
    if any(row["qos_passed"] is not None for row in rows):
        msg += f" ({hard_qos_failures} hard QoS failure(s))"
    print(f"{msg}; results: {csv_path}")
    return 0 if (passed_count == len(rows) and hard_qos_failures == 0 and not stopped_early) else 1


def grid_workload_label(workload):
    name = workload.get("kernel", workload["type"])
    size = workload.get("size", "default")
    return name if size == "default" else f"{name} ({size})"


def grid_plot_layout(axes, points):
    memory = axes["memory"]
    workloads = [grid_workload_label(workload) for workload in axes.get("workload", [])]
    references, chiplets = {}, {}
    for point in points:
        manifest = point["manifest"]
        workload = manifest["workload"]
        group = (grid_workload_label(workload), manifest["memory"])
        cid = point["configuration_id"]
        if manifest["architecture"] == "crossbar":
            references[group] = cid
        else:
            link = manifest["interconnect"]
            key = (link["link_bandwidth"], link["req_queue_size"], link["resp_queue_size"])
            chiplets[group, link["link_delay"], key] = cid

    if "interconnect.link_delay" in axes:
        delays = axes["interconnect.link_delay"]
        has_workload_axis = "workload" in axes and len(axes["workload"]) > 1
        has_ot_axis = "initiators.npu.max_outstanding" in axes
        if has_workload_axis or has_ot_axis:
            ot_values = axes.get("initiators.npu.max_outstanding", [None])
            wl_list = workloads or [grid_workload_label(points[0]["manifest"]["workload"])]
            by_delay, ref_by_key = {}, {}
            for point in points:
                manifest = point["manifest"]
                cid = point["configuration_id"]
                wl_lbl = grid_workload_label(manifest["workload"])
                mem_name = manifest["memory"]
                ot = manifest.get("initiators", {}).get("npu", {}).get("max_outstanding") if has_ot_axis else None
                key = (wl_lbl, mem_name, ot)
                if manifest["architecture"] == "crossbar":
                    ref_by_key[key] = cid
                else:
                    by_delay[key, manifest["interconnect"]["link_delay"]] = cid
            row_labels, rows, breaks = [], [], []
            for wl_lbl, mem_name in itertools.product(wl_list, memory):
                for ot in ot_values:
                    key = (wl_lbl, mem_name, ot)
                    label_parts = []
                    if has_workload_axis:
                        label_parts.append(wl_lbl.title())
                    label_parts.append(mem_name.upper())
                    if has_ot_axis:
                        label_parts.append(f"OT={ot}")
                    row_labels.append(" · ".join(label_parts))
                    rows.append([ref_by_key.get(key), *(by_delay.get((key, delay)) for delay in delays)])
                if has_ot_axis and len(ot_values) > 1:
                    breaks.append(len(rows))
            if breaks and breaks[-1] == len(rows):
                breaks.pop()
            return "Suite B", ["Crossbar", *delays], row_labels, rows, breaks
        by_delay = {(group, delay): cid for (group, delay, _), cid in chiplets.items()}
        groups = list(dict.fromkeys(group for group, _ in by_delay))
        rows = [[references.get(group), *(by_delay[group, delay] for delay in delays)]
                for group in groups]
        return "Suite B", ["Crossbar", *delays], [m.upper() for _, m in groups], rows, []

    if "interconnect.resp_queue_size" in axes:
        bandwidths = axes["interconnect.link_bandwidth"]
        requests = axes["interconnect.req_queue_size"]
        responses = axes["interconnect.resp_queue_size"]
        groups = list(itertools.product(workloads, memory))
        by_queue = {(group, key): cid for (group, _, key), cid in chiplets.items()}
        columns = list(itertools.product(bandwidths, requests))
        row_labels, rows = [], []
        for group in groups:
            for index, response in enumerate(responses):
                row_labels.append(f"{group[0].title()} · {group[1].upper()} · {response}")
                rows.append([references.get(group) if index == 0 else None, *(
                    by_queue[group, (bandwidth, request, response)]
                    for bandwidth, request in columns)])
        column_labels = ["Crossbar", *(f"{bandwidth}\n{request} slots" for bandwidth, request in columns)]
        return "Suite C", column_labels, row_labels, rows, list(range(len(responses), len(rows), len(responses)))

    rows = [[references[workload, target] for target in memory] for workload in workloads]
    return "Suite A", [m.upper() for m in memory], [w.title() for w in workloads], rows, []


def plot_grid(suite_path, results_root, output, metrics):
    """Generate editable Excalidraw heatmap boards (.excalidraw + .png) for Suite A, B, or C."""
    import excalidraw_graphs
    excalidraw_graphs.generate_grid_heatmaps(suite_path, results_root, output, metrics)


def grid_plot_result_paths(root, expected_ids):
    batch_csv = root / "sweep.csv"
    if batch_csv.is_file():
        with batch_csv.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if {row.get("configuration_id") for row in rows} == expected_ids and all(
                row.get("result_path") for row in rows):
            return [root / row["result_path"] for row in rows if (root / row["result_path"]).is_file()]
    return sorted(root.rglob("results.json"), key=lambda path: (path.stat().st_mtime_ns, path))


def _load_suite_results(suite_path, results_root):
    points = plan_grid(suite_path)
    expected_ids = {point["configuration_id"] for point in points}
    results = {}
    for path in grid_plot_result_paths(results_root, expected_ids):
        result = load(path)
        cid = result.get("configuration_id")
        if cid not in expected_ids:
            continue
        passed = result.get("simulation_passed") is True
        if passed or not results.get(cid, (False, {}))[0]:
            results[cid] = (passed, grid_metric_values(result, path) if passed else {})
    return points, results


def pareto_frontier_indices(items, objectives):
    """Return exact non-dominated indices and strict domination counts.

    objectives is a sequence of (metric_key, maximize_bool). Item A strictly
    dominates item B iff A is at least as good as B on every objective and
    strictly better on at least one objective.
    """
    valid = []
    for idx, item in enumerate(items):
        vec = []
        ok = True
        for key, maximize in objectives:
            val = item.get(key)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                ok = False
                break
            vec.append(float(val) if maximize else -float(val))
        if ok:
            valid.append((idx, vec))

    dominated = set()
    dominates_count = {idx: 0 for idx, _ in valid}
    for i, vi in valid:
        for j, vj in valid:
            if i == j:
                continue
            if all(a >= b for a, b in zip(vi, vj)) and any(a > b for a, b in zip(vi, vj)):
                dominated.add(j)
                dominates_count[i] += 1
    frontier = [idx for idx, _ in valid if idx not in dominated]
    return frontier, dominates_count


def _export_suite_c_pareto_tables(suite_path, output, axes, points, passed):
    memories = list(axes["memory"])
    workloads = [grid_workload_label(w) for w in axes.get("workload", [])]
    slice_designs = {}
    for point in points:
        m = point["manifest"]
        cid = point["configuration_id"]
        if cid not in passed or m["architecture"] == "crossbar":
            continue
        wlabel = grid_workload_label(m["workload"])
        mem = m["memory"]
        metrics = dict(passed[cid])
        req_stalls = metrics.get("req_queue_full_stalls")
        resp_stalls = metrics.get("resp_queue_full_stalls")
        if isinstance(req_stalls, (int, float)) or isinstance(resp_stalls, (int, float)):
            metrics["total_queue_stalls"] = (req_stalls or 0) + (resp_stalls or 0)
        ic = m["interconnect"]
        rq = ic["req_queue_size"]
        rsq = ic.get("resp_queue_size", rq)
        slice_designs.setdefault((wlabel, mem), []).append({
            "configuration_id": cid,
            "workload": wlabel,
            "memory": mem,
            "link_bandwidth": ic["link_bandwidth"],
            "req_queue_size": rq,
            "resp_queue_size": rsq,
            "total_queue_slots": rq + rsq,
            **metrics,
        })

    frontier_export = []
    for wlabel in workloads:
        for mem in memories:
            designs = slice_designs.get((wlabel, mem), [])
            if not designs:
                continue
            stall_key = ("total_queue_stalls"
                         if any(isinstance(d.get("total_queue_stalls"), (int, float)) for d in designs)
                         else "retry_requests_sent")
            f_dsp, dom_dsp = pareto_frontier_indices(designs, [("aggregate_throughput", True), ("dsp_p95_read_ns", False)])
            f_mcu, dom_mcu = pareto_frontier_indices(designs, [("aggregate_throughput", True), ("mcu_p95_read_ns", False)])
            f_buf, dom_buf = pareto_frontier_indices(designs, [("aggregate_throughput", True), ("total_queue_slots", False)])
            f_stl, dom_stl = pareto_frontier_indices(designs, [("aggregate_throughput", True), (stall_key, False)])
            f_4d, dom_4d = pareto_frontier_indices(designs, [
                ("aggregate_throughput", True),
                ("dsp_p95_read_ns", False),
                ("mcu_p95_read_ns", False),
                ("total_queue_slots", False),
            ])
            any_front = set(f_dsp) | set(f_mcu) | set(f_buf) | set(f_stl) | set(f_4d)
            for idx in sorted(any_front, key=lambda i: (-dom_4d.get(i, 0), -designs[i].get("aggregate_throughput", 0))):
                d = designs[idx]
                frontier_export.append({
                    "workload": wlabel,
                    "memory": mem,
                    "configuration_id": d["configuration_id"],
                    "link_bandwidth": d["link_bandwidth"],
                    "req_queue_size": d["req_queue_size"],
                    "resp_queue_size": d["resp_queue_size"],
                    "total_queue_slots": d["total_queue_slots"],
                    "slice_design_count": len(designs),
                    "on_tp_vs_dsp_p95": idx in f_dsp,
                    "on_tp_vs_mcu_p95": idx in f_mcu,
                    "on_tp_vs_buffer_slots": idx in f_buf,
                    "on_tp_vs_stalls": idx in f_stl,
                    "on_joint_4d": idx in f_4d,
                    "dominates_tp_vs_dsp_p95": dom_dsp.get(idx, 0),
                    "dominates_tp_vs_mcu_p95": dom_mcu.get(idx, 0),
                    "dominates_tp_vs_buffer_slots": dom_buf.get(idx, 0),
                    "dominates_tp_vs_stalls": dom_stl.get(idx, 0),
                    "dominates_joint_4d": dom_4d.get(idx, 0),
                    "aggregate_throughput": d.get("aggregate_throughput"),
                    "npu_throughput": d.get("npu_throughput"),
                    "dsp_p95_read_ns": d.get("dsp_p95_read_ns"),
                    "mcu_p95_read_ns": d.get("mcu_p95_read_ns"),
                    "req_queue_full_stalls": d.get("req_queue_full_stalls"),
                    "resp_queue_full_stalls": d.get("resp_queue_full_stalls"),
                    "retry_requests_sent": d.get("retry_requests_sent"),
                    "wall_seconds": d.get("wall_seconds"),
                })

    if not frontier_export:
        return []
    fields = list(frontier_export[0].keys())
    csv_out = output / "suite_c_pareto_frontier.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(frontier_export)
    json_out = output / "suite_c_pareto_frontier.json"
    json_out.write_text(json.dumps({
        "schema_version": SCHEMA,
        "suite": str(suite_path),
        "objectives": {
            "tp_vs_dsp_p95": [["aggregate_throughput", "max"], ["dsp_p95_read_ns", "min"]],
            "tp_vs_mcu_p95": [["aggregate_throughput", "max"], ["mcu_p95_read_ns", "min"]],
            "tp_vs_buffer_slots": [["aggregate_throughput", "max"], ["total_queue_slots", "min"]],
            "tp_vs_stalls": [["aggregate_throughput", "max"], ["total_queue_stalls", "min"]],
            "joint_4d": [
                ["aggregate_throughput", "max"], ["dsp_p95_read_ns", "min"],
                ["mcu_p95_read_ns", "min"], ["total_queue_slots", "min"],
            ],
        },
        "frontier_designs": frontier_export,
    }, indent=2) + "\n", encoding="utf-8")
    return ["suite_c_pareto_frontier.csv", "suite_c_pareto_frontier.json"]


def _export_suite_b_best_ot_tables(output, axes, points, passed):
    memories = axes["memory"]
    delays = axes["interconnect.link_delay"]
    ot_values = axes.get("initiators.npu.max_outstanding")
    if not ot_values:
        return []
    workloads = [grid_workload_label(w) for w in axes.get("workload", [])] or [
        grid_workload_label(points[0]["manifest"]["workload"])
    ]
    by_key, refs = {}, {}
    for point in points:
        m = point["manifest"]
        cid = point["configuration_id"]
        if cid not in passed:
            continue
        wl = grid_workload_label(m["workload"])
        mem = m["memory"]
        ot = m.get("initiators", {}).get("npu", {}).get("max_outstanding")
        if m["architecture"] == "crossbar":
            refs[wl, mem, ot] = passed[cid]
        else:
            by_key[wl, mem, ot, m["interconnect"]["link_delay"]] = passed[cid]

    best_rows = []
    for wl in workloads:
        for mem in memories:
            for delay in [None] + list(delays):
                valid_tp = []
                for ot in ot_values:
                    rec = refs.get((wl, mem, ot)) if delay is None else by_key.get((wl, mem, ot, delay))
                    if rec and isinstance(rec.get("npu_throughput"), (int, float)):
                        valid_tp.append((
                            ot, rec["npu_throughput"], rec.get("aggregate_throughput"),
                            rec.get("dsp_p95_read_ns"), rec.get("req_queue_full_stalls"),
                        ))
                if not valid_tp:
                    continue
                best = max(valid_tp, key=lambda item: item[1])
                peak_tp = best[1]
                sweet = next(item for item in valid_tp if item[1] >= 0.95 * peak_tp)
                best_rows.append({
                    "workload": wl,
                    "memory": mem,
                    "interconnect": "xbar" if delay is None else f"chiplet_naive_{delay}",
                    "link_delay": "" if delay is None else delay,
                    "best_ot_npu_throughput": best[0],
                    "peak_npu_throughput_GBps": round(peak_tp, 4),
                    "best_ot_aggregate_throughput_GBps": None if best[2] is None else round(best[2], 4),
                    "best_ot_dsp_p95_read_ns": best[3],
                    "best_ot_req_queue_full_stalls": best[4],
                    "sweet_spot_ot_95pct": sweet[0],
                    "sweet_spot_npu_throughput_GBps": round(sweet[1], 4),
                    "sweet_spot_dsp_p95_read_ns": sweet[3],
                    "sweet_spot_req_queue_full_stalls": sweet[4],
                })
    if not best_rows:
        return []
    with (output / "suite_b_best_ot.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(best_rows[0].keys()))
        writer.writeheader()
        writer.writerows(best_rows)
    (output / "suite_b_best_ot.json").write_text(json.dumps(best_rows, indent=2) + "\n", encoding="utf-8")
    return ["suite_b_best_ot.csv", "suite_b_best_ot.json"]


def plot_summary(suite_path, results_root, output):
    """Generate all Suite A, B, or C charts as editable Excalidraw boards plus CSV/JSON tables."""
    suite_spec = load(suite_path)
    axes = suite_spec["axes"]
    points, results = _load_suite_results(suite_path, results_root)
    passed = {cid: metrics for cid, (ok, metrics) in results.items() if ok}
    if not passed:
        raise ValueError(f"no successful results match {suite_path} in {results_root}")
    output.mkdir(parents=True, exist_ok=True)

    import excalidraw_graphs
    boards = excalidraw_graphs.generate_suite_boards(suite_path, results_root, output)
    written = [exc.stem for exc, _ in boards]
    if "interconnect.req_queue_size" in axes:
        written.extend(_export_suite_c_pareto_tables(suite_path, output, axes, points, passed))
    elif "interconnect.link_delay" in axes:
        written.extend(_export_suite_b_best_ot_tables(output, axes, points, passed))
    print(f"Wrote {len(written)} Excalidraw summary output(s) to {output}: {', '.join(written)}")


def plot_excalidraw(suite_path, results_root, output):
    """Generate consistent editable Excalidraw boards (.excalidraw + .png) via excalidraw_graphs."""
    import excalidraw_graphs
    excalidraw_graphs.generate_suite_boards(suite_path, results_root, output)


def write_raster_plots(root, rows, fixed, x_title):
    """Generate editable Excalidraw boards (.excalidraw + .png) for 1D parameter sweeps."""
    import excalidraw_graphs
    excalidraw_graphs.generate_sweep_boards(root, rows, fixed, x_title)


if __name__ == "__main__":
    try: sys.exit(main())
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr); sys.exit(2)
