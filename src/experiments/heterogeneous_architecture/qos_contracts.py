"""Configurable QoS contracts for RAPAF heterogeneous architecture experiments.

Supports best-effort, soft (bounded violation rate), and hard QoS contracts
evaluated against per-initiator latency, per-block latency sample arrays,
completion time, and achieved payload bandwidth.
"""

import math


QOS_MODES = ("best_effort", "soft", "hard")

QOS_METRICS = (
    "mean_read_latency_ns",
    "p50_read_latency_ns",
    "p95_read_latency_ns",
    "p99_read_latency_ns",
    "max_read_latency_ns",
    "mean_write_latency_ns",
    "p95_write_latency_ns",
    "p99_write_latency_ns",
    "max_write_latency_ns",
    "mean_block_latency_ns",
    "max_block_latency_ns",
    "block_latency_ns",
    "completion_time_us",
    "bandwidth_GBps",
)

QOS_OPS = ("<=", "<", ">=", ">")

ALLOWED_CONTRACT_KEYS = frozenset({
    "name",
    "target",
    "mode",
    "metric",
    "op",
    "threshold",
    "max_violation_rate",
})

_LATENCY_TICK_KEYS = {
    "mean_read_latency_ns": "mean_read",
    "p50_read_latency_ns": "p50_read",
    "p95_read_latency_ns": "p95_read",
    "p99_read_latency_ns": "p99_read",
    "max_read_latency_ns": "max_read",
    "mean_write_latency_ns": "mean_write",
    "p95_write_latency_ns": "p95_write",
    "p99_write_latency_ns": "p99_write",
    "max_write_latency_ns": "max_write",
}

_RATE_ATOL = 1e-12

# Built-in traffic-class catalog: maps semantic initiator categories to default
# QoS contract templates, runtime priority levels (0=highest, ready for future
# ChipletLink/SHUB arbitration), and recommended cache roles.
TRAFFIC_CLASS_PROFILES = {
    "control": {
        "priority": 0,
        "description": "Low-volume control/descriptor traffic (e.g., MCU)",
        "default_contract": {
            "mode": "hard",
            "metric": "p95_read_latency_ns",
            "op": "<=",
            "threshold": 300.0,
            "max_violation_rate": 0.0,
        },
        "cache_profile": {
            "structure": "unified",
            "l1": {
                "size": "16KiB",
                "assoc": 2,
                "tag_latency": 1,
                "data_latency": 1,
                "response_latency": 1,
                "allocate_policy": "write_allocate",
                "replacement_policy": "lru",
                "mshrs": 4,
            },
        },
    },
    "latency_sensitive": {
        "priority": 1,
        "description": "Real-time / tail-latency-sensitive traffic (e.g., DSP)",
        "default_contract": {
            "mode": "hard",
            "metric": "p95_read_latency_ns",
            "op": "<=",
            "threshold": 200.0,
            "max_violation_rate": 0.0,
        },
        "cache_profile": {
            "structure": "unified",
            "l1": {
                "size": "32KiB",
                "assoc": 4,
                "tag_latency": 2,
                "data_latency": 2,
                "response_latency": 2,
                "allocate_policy": "write_allocate",
                "replacement_policy": "fifo",
                "mshrs": 8,
            },
        },
    },
    "bandwidth_starving": {
        "priority": 2,
        "description": "Throughput-bound tensor/SLM traffic (e.g., NPU decode/GEMM)",
        "default_contract": {
            "mode": "best_effort",
            "metric": "bandwidth_GBps",
            "op": ">=",
            "threshold": 7.0,
            "max_violation_rate": 0.0,
        },
        "cache_profile": None,  # Bypass small private caches by default (Pareto winner for streaming)
    },
    "bandwidth": {
        "priority": 2,
        "description": "Alias for bandwidth_starving",
        "default_contract": {
            "mode": "best_effort",
            "metric": "bandwidth_GBps",
            "op": ">=",
            "threshold": 7.0,
            "max_violation_rate": 0.0,
        },
        "cache_profile": None,
    },
    "compute_bound": {
        "priority": 2,
        "description": "Compute-heavy traffic (e.g., SLM prefill / tiled conv)",
        "default_contract": {
            "mode": "soft",
            "metric": "bandwidth_GBps",
            "op": ">=",
            "threshold": 4.0,
            "max_violation_rate": 0.0,
        },
        "cache_profile": None,
    },
    "best_effort": {
        "priority": 3,
        "description": "Low-priority background traffic",
        "default_contract": {
            "mode": "best_effort",
            "metric": "p99_read_latency_ns",
            "op": "<=",
            "threshold": 1000.0,
            "max_violation_rate": 0.0,
        },
        "cache_profile": None,
    },
}


def register_traffic_class(name, profile, *, overwrite=False):
    """Register a custom traffic-class profile for auto QoS/cache generation."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("traffic class name must be a non-empty string")
    key = name.strip()
    if key in TRAFFIC_CLASS_PROFILES and not overwrite:
        raise ValueError(f"traffic class {key!r} is already registered")
    if not isinstance(profile, dict) or "default_contract" not in profile:
        raise ValueError("traffic class profile must be a dict containing 'default_contract'")
    TRAFFIC_CLASS_PROFILES[key] = dict(profile)
    return TRAFFIC_CLASS_PROFILES[key]


def build_default_contracts_for_classes(initiators):
    """Auto-generate validated ``class:<name>`` QoS contracts from initiator traffic_class tags."""
    if not isinstance(initiators, dict) or not initiators:
        raise ValueError("auto qos_contracts requires a non-empty initiators mapping")
    seen_classes = []
    for cfg in initiators.values():
        if not isinstance(cfg, dict):
            continue
        tc = cfg.get("traffic_class")
        if isinstance(tc, str) and tc.strip():
            tc_clean = tc.strip()
            if tc_clean not in seen_classes:
                seen_classes.append(tc_clean)
    if not seen_classes:
        raise ValueError(
            "qos_contracts='auto' requires at least one initiator with a 'traffic_class' field "
            f"(built-in classes: {', '.join(sorted(TRAFFIC_CLASS_PROFILES))})"
        )
    contracts = []
    for tc in seen_classes:
        profile = TRAFFIC_CLASS_PROFILES.get(tc)
        if profile is None:
            raise ValueError(
                f"unknown traffic_class {tc!r} for auto qos_contracts "
                f"(registered: {', '.join(sorted(TRAFFIC_CLASS_PROFILES))})"
            )
        tmpl = dict(profile["default_contract"])
        contracts.append({
            "name": f"auto_{tc}_{tmpl['metric']}",
            "target": f"class:{tc}",
            **tmpl,
        })
    return validate_qos_contracts(contracts)


def _is_finite_number(value):
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def default_op_for_metric(metric):
    return ">=" if metric == "bandwidth_GBps" else "<="


def validate_qos_contracts(contracts):
    """Validate and normalize a non-empty list of QoS contract dicts."""
    if not isinstance(contracts, list) or not contracts:
        raise ValueError("qos_contracts must be a non-empty list of contract objects")

    normalized = []
    seen_names = set()
    for index, contract in enumerate(contracts):
        prefix = f"qos_contracts[{index}]"
        if not isinstance(contract, dict):
            raise ValueError(f"{prefix}: contract must be a dict")

        unknown = sorted(set(contract.keys()) - ALLOWED_CONTRACT_KEYS)
        if unknown:
            raise ValueError(f"{prefix}: unsupported field(s): {', '.join(unknown)}")

        raw_name = contract.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"{prefix}: 'name' must be a non-empty string")
        name = raw_name.strip()
        if name in seen_names:
            raise ValueError(f"{prefix}: duplicate contract name {name!r}")
        seen_names.add(name)

        raw_target = contract.get("target")
        if not isinstance(raw_target, str) or not raw_target.strip():
            raise ValueError(f"{prefix} ({name}): 'target' must be a non-empty string")
        target = raw_target.strip()
        if target.startswith("class:"):
            traffic_class = target[len("class:"):].strip()
            if not traffic_class:
                raise ValueError(
                    f"{prefix} ({name}): 'class:<traffic_class>' target requires a non-empty class name"
                )
            target = f"class:{traffic_class}"

        mode = contract.get("mode")
        if not isinstance(mode, str) or mode not in QOS_MODES:
            raise ValueError(
                f"{prefix} ({name}): 'mode' must be one of {', '.join(QOS_MODES)}"
            )

        metric = contract.get("metric")
        if not isinstance(metric, str) or metric not in QOS_METRICS:
            raise ValueError(
                f"{prefix} ({name}): 'metric' must be one of {', '.join(QOS_METRICS)}"
            )

        op = contract.get("op")
        if op is None:
            op = default_op_for_metric(metric)
        elif not isinstance(op, str) or op not in QOS_OPS:
            raise ValueError(
                f"{prefix} ({name}): 'op' must be one of {', '.join(QOS_OPS)}"
            )

        threshold = contract.get("threshold")
        if not _is_finite_number(threshold) or float(threshold) <= 0.0:
            raise ValueError(
                f"{prefix} ({name}): 'threshold' must be a finite number > 0"
            )

        raw_rate = contract.get("max_violation_rate", 0.0)
        if raw_rate is None:
            raw_rate = 0.0
        if not _is_finite_number(raw_rate) or not (0.0 <= float(raw_rate) <= 1.0):
            raise ValueError(
                f"{prefix} ({name}): 'max_violation_rate' must be a finite float in [0.0, 1.0]"
            )
        max_violation_rate = float(raw_rate)
        if mode == "hard" and max_violation_rate > 0.0:
            raise ValueError(
                f"{prefix} ({name}): hard contracts require max_violation_rate == 0.0"
            )

        normalized.append({
            "name": name,
            "target": target,
            "mode": mode,
            "metric": metric,
            "op": op,
            "threshold": float(threshold),
            "max_violation_rate": max_violation_rate,
        })

    return normalized


def _resolve_traffic_class(initiator_id, summary, manifest_initiators):
    if isinstance(summary, dict):
        direct = summary.get("traffic_class")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()
    if isinstance(manifest_initiators, dict):
        cfg = manifest_initiators.get(initiator_id)
        if isinstance(cfg, dict):
            configured = cfg.get("traffic_class")
            if isinstance(configured, str) and configured.strip():
                return configured.strip()
    if isinstance(summary, dict):
        params = summary.get("parameters")
        if isinstance(params, dict):
            param_cls = params.get("traffic_class")
            if isinstance(param_cls, str) and param_cls.strip():
                return param_cls.strip()
    return None


def _match_targets(contract, summaries, manifest_initiators):
    target = contract["target"]
    if target == "*":
        matched = list(summaries.keys())
    elif target.startswith("class:"):
        wanted = target[len("class:"):]
        matched = [
            init_id
            for init_id, summary in summaries.items()
            if _resolve_traffic_class(init_id, summary, manifest_initiators) == wanted
        ]
    else:
        matched = [target] if target in summaries else []

    if not matched:
        raise ValueError(
            f"QoS contract {contract['name']!r} target {target!r} matched no initiators"
        )
    return matched


def _require_metric_number(value, contract_name, initiator_id, field_label):
    if not _is_finite_number(value):
        raise ValueError(
            f"QoS contract {contract_name!r} on initiator {initiator_id!r}: "
            f"missing or non-finite {field_label}"
        )
    return float(value)


def _extract_metric_samples(metric, summary, tick_frequency_hz, contract_name, initiator_id):
    if not isinstance(summary, dict):
        raise ValueError(
            f"QoS contract {contract_name!r}: summary for initiator {initiator_id!r} must be a dict"
        )

    if metric == "bandwidth_GBps":
        bps = _require_metric_number(
            (summary.get("payload") or {}).get("bandwidth_Bps"),
            contract_name,
            initiator_id,
            "payload.bandwidth_Bps",
        )
        return [bps / 1e9]

    ns_scale = 1e9 / tick_frequency_hz
    us_scale = 1e6 / tick_frequency_hz

    if metric in _LATENCY_TICK_KEYS:
        tick_key = _LATENCY_TICK_KEYS[metric]
        ticks = _require_metric_number(
            (summary.get("latency_ticks") or {}).get(tick_key),
            contract_name,
            initiator_id,
            f"latency_ticks.{tick_key}",
        )
        return [ticks * ns_scale]

    measurement = summary.get("measurement") or {}
    if metric == "mean_block_latency_ns":
        ticks = _require_metric_number(
            measurement.get("mean_block_ticks"),
            contract_name,
            initiator_id,
            "measurement.mean_block_ticks",
        )
        return [ticks * ns_scale]

    if metric == "max_block_latency_ns":
        ticks = _require_metric_number(
            measurement.get("max_block_ticks"),
            contract_name,
            initiator_id,
            "measurement.max_block_ticks",
        )
        return [ticks * ns_scale]

    if metric == "completion_time_us":
        ticks = _require_metric_number(
            measurement.get("elapsed_ticks"),
            contract_name,
            initiator_id,
            "measurement.elapsed_ticks",
        )
        return [ticks * us_scale]

    if metric == "block_latency_ns":
        block_ticks = measurement.get("block_ticks")
        if not isinstance(block_ticks, list) or not block_ticks:
            raise ValueError(
                f"QoS contract {contract_name!r} on initiator {initiator_id!r}: "
                "measurement.block_ticks must be a non-empty list"
            )
        samples = []
        for idx, raw_tick in enumerate(block_ticks):
            tick_val = _require_metric_number(
                raw_tick,
                contract_name,
                initiator_id,
                f"measurement.block_ticks[{idx}]",
            )
            samples.append(tick_val * ns_scale)
        return samples

    raise ValueError(f"unsupported QoS metric: {metric!r}")


def _check_sample(sample, op, threshold):
    """Return (is_compliant, signed_margin) where margin >= 0 means headroom."""
    if op == "<=":
        return sample <= threshold, threshold - sample
    if op == "<":
        return sample < threshold, threshold - sample
    if op == ">=":
        return sample >= threshold, sample - threshold
    if op == ">":
        return sample > threshold, sample - threshold
    raise ValueError(f"unsupported operator: {op!r}")


def evaluate_qos_contracts(contracts, summaries, tick_frequency_hz, manifest_initiators=None):
    """Evaluate validated QoS contracts against initiator summaries."""
    normalized = validate_qos_contracts(contracts)
    if not isinstance(summaries, dict) or not summaries:
        raise ValueError("summaries must be a non-empty dict keyed by initiator ID")
    if not _is_finite_number(tick_frequency_hz) or float(tick_frequency_hz) <= 0.0:
        raise ValueError("tick_frequency_hz must be a finite number > 0")
    if manifest_initiators is not None and not isinstance(manifest_initiators, dict):
        raise ValueError("manifest_initiators must be a dict when provided")

    freq_hz = float(tick_frequency_hz)
    entries = []
    hard_failure_count = 0
    soft_failure_count = 0
    best_effort_miss_count = 0

    for contract in normalized:
        matched_initiators = _match_targets(contract, summaries, manifest_initiators)
        op = contract["op"]
        threshold = contract["threshold"]
        mode = contract["mode"]
        metric = contract["metric"]
        max_vr = contract["max_violation_rate"]

        for initiator_id in matched_initiators:
            summary = summaries[initiator_id]
            samples = _extract_metric_samples(
                metric, summary, freq_hz, contract["name"], initiator_id
            )
            checks = [_check_sample(val, op, threshold) for val in samples]
            sample_count = len(samples)
            violation_count = sum(1 for ok, _ in checks if not ok)
            violation_rate = violation_count / sample_count
            margins = [margin for _, margin in checks]
            observed_max = max(samples)
            observed_min = min(samples)
            observed = (
                samples[0]
                if sample_count == 1
                else (observed_max if op in ("<=", "<") else observed_min)
            )
            worst_margin = min(margins)

            if max_vr == 0.0:
                passed = violation_count == 0
            else:
                passed = violation_count == 0 or violation_rate <= max_vr + _RATE_ATOL

            if passed:
                status = "passed"
            elif mode == "hard":
                status = "hard_failed"
                hard_failure_count += 1
            elif mode == "soft":
                status = "soft_failed"
                soft_failure_count += 1
            else:
                status = "best_effort_missed"
                best_effort_miss_count += 1

            entries.append({
                "name": contract["name"],
                "target": contract["target"],
                "initiator": initiator_id,
                "traffic_class": _resolve_traffic_class(
                    initiator_id, summary, manifest_initiators
                ),
                "mode": mode,
                "metric": metric,
                "op": op,
                "threshold": threshold,
                "max_violation_rate": max_vr,
                "observed": observed,
                "observed_min": observed_min,
                "observed_max": observed_max,
                "sample_count": sample_count,
                "violation_count": violation_count,
                "violation_rate": violation_rate,
                "worst_margin": worst_margin,
                "passed": passed,
                "status": status,
            })

    any_hard_failed = hard_failure_count > 0
    any_soft_failed = soft_failure_count > 0
    return {
        "contracts_evaluated": len(entries),
        "qos_passed": not any_hard_failed,
        "hard_failed": any_hard_failed,
        "soft_failed": any_soft_failed,
        "hard_failure_count": hard_failure_count,
        "soft_failure_count": soft_failure_count,
        "best_effort_miss_count": best_effort_miss_count,
        "results": entries,
    }
