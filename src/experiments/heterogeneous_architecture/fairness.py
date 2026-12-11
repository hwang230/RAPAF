"""Cross-initiator fairness, tail-amplification, and interference telemetry.

Computes deterministic, finite JSON-safe metrics across arbitrary initiator
summary dictionaries (DSP, NPU, MCU, or custom multi-initiator topologies).
"""

import math


def _finite_nonneg(value, field_name):
    """Coerce a non-negative finite int/float to float, or None if absent/non-finite."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric, got {value!r}")
    if not math.isfinite(value):
        return None
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative, got {value!r}")
    return float(value)


def _safe_ratio(numerator, denominator):
    """Return numerator / denominator when denominator > 0 and both are finite."""
    if numerator is None or denominator is None or denominator <= 0.0:
        return None
    ratio = numerator / denominator
    return ratio if math.isfinite(ratio) else None


def jains_fairness_index(values):
    """Compute Jain's fairness index (sum x_i)^2 / (n * sum x_i^2).

    Returns None when ``values`` is empty or all entries are zero.
    """
    xs = []
    for idx, val in enumerate(values):
        coerced = _finite_nonneg(val, f"values[{idx}]")
        xs.append(0.0 if coerced is None else coerced)
    n = len(xs)
    if n == 0:
        return None
    total = sum(xs)
    sum_sq = sum(x * x for x in xs)
    if total <= 0.0 or sum_sq <= 0.0:
        return None
    index = (total * total) / (n * sum_sq)
    if not math.isfinite(index):
        return None
    # Guard against 1-ULP IEEE-754 rounding above 1.0 or below 1/n.
    return min(1.0, max(0.0, index))


def _initiator_bandwidth_bps(summary, tick_frequency_hz):
    payload = summary.get("payload") or {}
    if not isinstance(payload, dict):
        raise ValueError("initiator summary 'payload' must be an object")
    if "bandwidth_Bps" in payload and payload["bandwidth_Bps"] is not None:
        bw = _finite_nonneg(payload["bandwidth_Bps"], "payload.bandwidth_Bps")
        return 0.0 if bw is None else bw
    if (
        tick_frequency_hz is not None
        and not isinstance(tick_frequency_hz, bool)
        and isinstance(tick_frequency_hz, (int, float))
        and math.isfinite(tick_frequency_hz)
        and tick_frequency_hz > 0
    ):
        bytes_read = _finite_nonneg(payload.get("bytes_read", 0), "payload.bytes_read") or 0.0
        bytes_written = _finite_nonneg(payload.get("bytes_written", 0), "payload.bytes_written") or 0.0
        measurement = summary.get("measurement") or {}
        elapsed = (
            _finite_nonneg(measurement.get("elapsed_ticks"), "measurement.elapsed_ticks")
            if isinstance(measurement, dict)
            else None
        )
        if elapsed is not None and elapsed > 0.0:
            bw = (bytes_read + bytes_written) * float(tick_frequency_hz) / elapsed
            return bw if math.isfinite(bw) else 0.0
    return 0.0


def compute_fairness_metrics(summaries, tick_frequency_hz=None):
    """Compute cross-initiator fairness, latency spread, and interference metrics.

    Parameters
    ----------
    summaries : dict
        Mapping of initiator ID -> initiator summary dict.
    tick_frequency_hz : float or None, optional
        Simulator tick frequency in Hz (used only as fallback when a summary
        omits ``payload.bandwidth_Bps``).

    Returns
    -------
    dict
        Deterministic, finite JSON-safe fairness and interference bundle.
    """
    if not isinstance(summaries, dict):
        raise ValueError("summaries must be a dict mapping initiator ID to summary object")
    for init_id, summary in summaries.items():
        if not isinstance(init_id, str) or not init_id:
            raise ValueError(f"initiator ID must be a non-empty string, got {init_id!r}")
        if not isinstance(summary, dict):
            raise ValueError(f"summary for initiator {init_id!r} must be a dict")

    if not summaries:
        return {
            "initiator_count": 0,
            "jains_bandwidth_index": None,
            "jains_request_completion_index": None,
            "bandwidth_share": {},
            "read_latency_spread_ratio": None,
            "p95_read_latency_spread_ratio": None,
            "tail_amplification": {},
            "rejection_share": {},
            "retry_intensity": {},
        }

    # Sort IDs for accumulation order so floating-point sums are key-order invariant,
    # while emitting per-initiator dictionaries in deterministic sorted key order.
    ordered_ids = sorted(summaries.keys())

    bandwidths = {}
    completed_work_requests = {}
    rejected_counts = {}
    attempt_counts = {}
    mean_reads = []
    p95_reads = []
    tail_amplification = {}

    for init_id in ordered_ids:
        summary = summaries[init_id]
        bandwidths[init_id] = _initiator_bandwidth_bps(summary, tick_frequency_hz)

        requests = summary.get("requests") or {}
        if not isinstance(requests, dict):
            raise ValueError(f"{init_id}: 'requests' must be an object")
        work_reads = _finite_nonneg(
            requests.get("work_reads_completed", 0),
            f"{init_id}.requests.work_reads_completed",
        ) or 0.0
        work_writes = _finite_nonneg(
            requests.get("work_writes_completed", 0),
            f"{init_id}.requests.work_writes_completed",
        ) or 0.0
        completed_work_requests[init_id] = work_reads + work_writes

        raw_rejected = (
            requests["rejected_attempts"]
            if "rejected_attempts" in requests
            else requests.get("rejected", 0)
        )
        rejected = _finite_nonneg(raw_rejected, f"{init_id}.requests.rejected_attempts") or 0.0
        attempts = _finite_nonneg(
            requests.get("attempts", 0),
            f"{init_id}.requests.attempts",
        ) or 0.0
        rejected_counts[init_id] = rejected
        attempt_counts[init_id] = attempts

        latency = summary.get("latency_ticks") or {}
        if not isinstance(latency, dict):
            raise ValueError(f"{init_id}: 'latency_ticks' must be an object")
        mean_read = _finite_nonneg(latency.get("mean_read"), f"{init_id}.latency_ticks.mean_read")
        p50_read = _finite_nonneg(latency.get("p50_read"), f"{init_id}.latency_ticks.p50_read")
        p95_read = _finite_nonneg(latency.get("p95_read"), f"{init_id}.latency_ticks.p95_read")
        p99_read = _finite_nonneg(latency.get("p99_read"), f"{init_id}.latency_ticks.p99_read")

        if mean_read is not None and mean_read > 0.0:
            mean_reads.append(mean_read)
        if p95_read is not None and p95_read > 0.0:
            p95_reads.append(p95_read)

        tail_amplification[init_id] = {
            "read_p95_over_p50": _safe_ratio(p95_read, p50_read),
            "read_p99_over_p50": _safe_ratio(p99_read, p50_read),
            "read_p99_over_mean": _safe_ratio(p99_read, mean_read),
        }

    sum_bw = sum(bandwidths[init_id] for init_id in ordered_ids)
    bandwidth_share = {
        init_id: (bandwidths[init_id] / sum_bw if sum_bw > 0.0 else 0.0)
        for init_id in ordered_ids
    }

    total_rejected = sum(rejected_counts[init_id] for init_id in ordered_ids)
    rejection_share = {
        init_id: (rejected_counts[init_id] / total_rejected if total_rejected > 0.0 else 0.0)
        for init_id in ordered_ids
    }

    retry_intensity = {
        init_id: (
            rejected_counts[init_id] / attempt_counts[init_id]
            if attempt_counts[init_id] > 0.0
            else 0.0
        )
        for init_id in ordered_ids
    }

    read_latency_spread = (
        _safe_ratio(max(mean_reads), min(mean_reads)) if mean_reads else None
    )
    p95_read_latency_spread = (
        _safe_ratio(max(p95_reads), min(p95_reads)) if p95_reads else None
    )

    return {
        "initiator_count": len(summaries),
        "jains_bandwidth_index": jains_fairness_index(
            [bandwidths[init_id] for init_id in ordered_ids]
        ),
        "jains_request_completion_index": jains_fairness_index(
            [completed_work_requests[init_id] for init_id in ordered_ids]
        ),
        "bandwidth_share": bandwidth_share,
        "read_latency_spread_ratio": read_latency_spread,
        "p95_read_latency_spread_ratio": p95_read_latency_spread,
        "tail_amplification": tail_amplification,
        "rejection_share": rejection_share,
        "retry_intensity": retry_intensity,
    }
