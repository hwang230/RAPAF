"""Unified, modular workload scheduler for RAPAF.

Translates any RAPAF workload (``synthetic``, ``ai_kernel``, ``ai_inference``,
multi-stage ``pipeline``, or custom registered builders) into a canonical
``schedule_v1`` operator sequence executed by ``SlmInitiator``.

Stdlib-only; safe to import without gem5 ``m5`` modules.
"""

import json
import pathlib
import re

from slm_workloads import (
    DEFAULT_SLM_BASE,
    DEFAULT_WINDOW_ALIGN,
    REQUEST_BYTES,
    SLM_SCHEMA_VERSION,
    build_qwen_schedule,
    load_slm_schedule,
    validate_slm_schedule,
)

SCHEDULE_SCHEMA_VERSION = SLM_SCHEMA_VERSION
SCHEDULE_ENGINES = ("auto", "legacy", "schedule")
REUSE_MODES = ("stream", "reuse")
# Reset bitmask for C++ SlmInitiator column 17 (reset_flags)
RESET_WEIGHT = 0x1
RESET_ACT = 0x2
RESET_KV_READ = 0x4
RESET_OUTPUT = 0x8

_LATENCY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(ps|ns|us|ms|s)\s*$", re.IGNORECASE)
_UNIT_TO_NS = {
    "ps": 1e-3,
    "ns": 1.0,
    "us": 1e3,
    "ms": 1e6,
    "s": 1e9,
}

SCHEDULE_BUILDERS = {}


def parse_latency_to_ns(value, *, allow_zero=True):
    """Parse a gem5 latency string (e.g. '100ns', '1us') or int ns into integer ns."""
    if isinstance(value, bool):
        raise ValueError(f"invalid latency value: {value!r}")
    if isinstance(value, (int, float)):
        ns = int(round(value))
    else:
        match = _LATENCY_RE.match(str(value))
        if not match:
            raise ValueError(f"invalid latency string: {value!r}")
        mag = float(match.group(1))
        unit = match.group(2).lower()
        ns = int(round(mag * _UNIT_TO_NS[unit]))
    if ns < 0:
        raise ValueError(f"latency must be non-negative, got {value!r}")
    if not allow_zero and ns == 0:
        return 1
    return ns


def register_schedule_builder(name, builder_fn, *, overwrite=False):
    """Register a custom workload-to-schedule builder function."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("builder name must be a non-empty string")
    if not callable(builder_fn):
        raise TypeError("builder_fn must be callable")
    if name in SCHEDULE_BUILDERS and not overwrite:
        raise ValueError(f"schedule builder {name!r} is already registered")
    SCHEDULE_BUILDERS[name] = builder_fn
    return builder_fn


def _finalize_schedule(ops, *, source, model_meta, inference_meta):
    for idx, op in enumerate(ops):
        op["op_id"] = idx
        op.setdefault("idle_gap_ns", 0)
        op.setdefault("reset_flags", 0)
    total_reads = sum(
        op["weight_reads"] + op["activation_reads"] + op["kv_reads"] for op in ops
    )
    total_writes = sum(op["output_writes"] + op["kv_writes"] for op in ops)
    total_bytes = sum(
        (op["weight_reads"] + op["activation_reads"] + op["kv_reads"]
         + op["output_writes"] + op["kv_writes"]) * op["request_size"]
        for op in ops
    )
    schedule = {
        "schema_version": SCHEDULE_SCHEMA_VERSION,
        "source": source,
        "model": model_meta,
        "inference": inference_meta,
        "summary": {
            "num_ops": len(ops),
            "total_read_requests": total_reads,
            "total_write_requests": total_writes,
            "total_payload_bytes": total_bytes,
        },
        "ops": ops,
    }
    return validate_schedule(schedule)


def validate_schedule(schedule):
    """Validate a canonical ``schedule_v1`` dict (superset of ``slm_schedule_v1``)."""
    validate_slm_schedule(schedule)
    for idx, op in enumerate(schedule["ops"]):
        idle = op.get("idle_gap_ns", 0)
        if isinstance(idle, bool) or not isinstance(idle, int) or idle < 0:
            raise ValueError(f"op[{idx}].idle_gap_ns must be a non-negative integer")
    return schedule


def schedule_from_profile(profile, num_blocks, *, phase_label=None):
    """Convert any synthetic or ai_kernel ``WorkloadProfile`` into a ``schedule_v1`` dict."""
    if isinstance(num_blocks, bool) or not isinstance(num_blocks, int) or num_blocks <= 0:
        raise ValueError(f"num_blocks must be a positive integer, got {num_blocks!r}")

    compute_ns = parse_latency_to_ns(profile.compute_delay, allow_zero=True)
    idle_ns = parse_latency_to_ns(profile.idle_gap, allow_zero=True)
    spacing_ns = parse_latency_to_ns(profile.request_spacing, allow_zero=False)
    style = profile.traffic_style
    phase = phase_label or style

    # Stream breakdown: AI kernels map aux->weights, input->act, state->kv.
    if profile.input_reads_per_block or profile.aux_reads_per_block or profile.state_reads_per_block:
        act_r = int(profile.input_reads_per_block)
        weight_r = int(profile.aux_reads_per_block)
        kv_r = int(profile.state_reads_per_block)
    else:
        act_r = int(profile.reads_per_block)
        weight_r = 0
        kv_r = 0
    out_w = int(profile.writes_per_block)

    ops = []
    if style == "npu_stream":
        ops.append({
            "op_id": 0,
            "phase": phase,
            "layer": 0,
            "step": 0,
            "op_name": style,
            "weight_reads": weight_r * num_blocks,
            "activation_reads": act_r * num_blocks,
            "kv_reads": kv_r * num_blocks,
            "output_writes": out_w * num_blocks,
            "kv_writes": 0,
            "compute_delay_ns": compute_ns,
            "request_size": int(profile.request_size),
            "stride": int(profile.stride),
            "max_outstanding": int(profile.max_outstanding),
            "request_spacing_ns": spacing_ns,
            "idle_gap_ns": 0,
        })
    else:
        for block in range(num_blocks):
            ops.append({
                "op_id": block,
                "phase": phase,
                "layer": 0,
                "step": block,
                "op_name": style,
                "weight_reads": weight_r,
                "activation_reads": act_r,
                "kv_reads": kv_r,
                "output_writes": out_w,
                "kv_writes": 0,
                "compute_delay_ns": compute_ns,
                "request_size": int(profile.request_size),
                "stride": int(profile.stride),
                "max_outstanding": int(profile.max_outstanding),
                "request_spacing_ns": spacing_ns,
                "idle_gap_ns": idle_ns if block + 1 < num_blocks else 0,
            })

    return _finalize_schedule(
        ops,
        source=f"profile:{profile.initiator}:{style}",
        model_meta={
            "name": f"{profile.initiator}:{style}",
            "role": profile.initiator,
            "traffic_style": style,
            "num_hidden_layers_simulated": 1,
        },
        inference_meta={
            "phase": phase,
            "precision": "fp16",
            "prompt_len": 0,
            "decode_tokens": num_blocks,
            "scale_factor": 1.0,
        },
    )


def _resolve_external_path(raw_path, config_path=None):
    p = pathlib.Path(raw_path)
    if p.is_absolute() and p.exists():
        return str(p)
    candidates = [p]
    if config_path:
        candidates.append(pathlib.Path(config_path).resolve().parent / raw_path)
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    candidates.append(repo_root / raw_path)
    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())
    raise ValueError(f"schedule file not found: {raw_path!r}")


def _build_synthetic_schedule(spec, *, role="dsp", profile=None, num_blocks=20, **_):
    if profile is None:
        from workloads import profile_for_role
        profile = profile_for_role(role, workload="synthetic")
    blocks = int(spec.get("num_blocks", num_blocks))
    return schedule_from_profile(profile, blocks, phase_label=spec.get("phase_label"))


def _build_ai_kernel_schedule(spec, *, role="npu", profile=None, num_blocks=20, **_):
    if profile is None:
        from workloads import profile_for_role
        kernel = spec.get("kernel")
        overrides = {}
        if spec.get("size") not in (None, "", "default"):
            overrides["preset"] = spec["size"]
        profile = profile_for_role(role, workload="ai_kernel", kernel=kernel, **overrides)
    blocks = int(spec.get("num_blocks", profile.work_blocks or num_blocks))
    return schedule_from_profile(profile, blocks, phase_label=spec.get("phase_label"))


def _build_ai_inference_schedule(spec, *, config_path=None, **_):
    sched_path = spec.get("schedule")
    if sched_path:
        resolved = _resolve_external_path(sched_path, config_path=config_path)
        return validate_schedule(load_slm_schedule(resolved))
    return validate_schedule(
        build_qwen_schedule(
            model=spec.get("model", "qwen2.5-0.5b"),
            phase=spec.get("phase", "prefill_decode"),
            prompt_len=int(spec.get("prompt_len", 128)),
            decode_tokens=int(spec.get("decode_tokens", 8)),
            precision=spec.get("precision", "int4"),
            activation_precision=spec.get("activation_precision", "fp16"),
            kv_precision=spec.get("kv_precision", "fp16"),
            num_layers=int(spec.get("num_layers", 2)),
            include_lm_head=bool(spec.get("include_lm_head", False)),
            on_chip_sram_bytes=int(spec.get("on_chip_sram_bytes", 524_288)),
            peak_flops=int(spec.get("peak_flops", 1_000_000_000_000)),
            scale_factor=float(spec.get("scale_factor", 1.0)),
        )
    )


def _build_custom_op_schedule(spec, **_):
    raw_ops = spec.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops:
        raise ValueError("custom_op workload requires a non-empty 'ops' list")
    ops = []
    for idx, item in enumerate(raw_ops):
        if not isinstance(item, dict):
            raise ValueError(f"custom_op ops[{idx}] must be an object")
        op = {
            "op_id": idx,
            "phase": str(item.get("phase", "custom")),
            "layer": int(item.get("layer", 0)),
            "step": int(item.get("step", idx)),
            "op_name": str(item.get("op_name", f"op_{idx}")),
            "weight_reads": int(item.get("weight_reads", 0)),
            "activation_reads": int(item.get("activation_reads", 1)),
            "kv_reads": int(item.get("kv_reads", 0)),
            "output_writes": int(item.get("output_writes", 1)),
            "kv_writes": int(item.get("kv_writes", 0)),
            "compute_delay_ns": parse_latency_to_ns(item.get("compute_delay_ns", item.get("compute_delay", 1))),
            "request_size": int(item.get("request_size", REQUEST_BYTES)),
            "stride": int(item.get("stride", item.get("request_size", REQUEST_BYTES))),
            "max_outstanding": int(item.get("max_outstanding", 8)),
            "request_spacing_ns": parse_latency_to_ns(
                item.get("request_spacing_ns", item.get("request_spacing", 1)),
                allow_zero=False,
            ),
            "idle_gap_ns": parse_latency_to_ns(item.get("idle_gap_ns", item.get("idle_gap", 0))),
        }
        ops.append(op)
    return _finalize_schedule(
        ops,
        source="custom_op",
        model_meta={"name": spec.get("name", "custom_ops"), "num_hidden_layers_simulated": 1},
        inference_meta={"phase": "custom", "precision": "fp16", "prompt_len": 0, "decode_tokens": len(ops), "scale_factor": 1.0},
    )


def _build_pipeline_schedule(spec, *, role="npu", num_blocks=20, config_path=None, **_):
    stages = spec.get("stages")
    if not isinstance(stages, list) or not stages:
        raise ValueError("pipeline workload requires a non-empty 'stages' list")
    combined_ops = []
    stage_names = []
    for s_idx, stage in enumerate(stages):
        if not isinstance(stage, dict):
            raise ValueError(f"pipeline stage[{s_idx}] must be an object")
        sub_sched = resolve_schedule(
            stage, role=role, num_blocks=num_blocks, config_path=config_path
        )
        stage_tag = stage.get("stage_name") or stage.get("kernel") or stage.get("type", f"stage_{s_idx}")
        stage_names.append(str(stage_tag))
        for op in sub_sched["ops"]:
            copied = dict(op)
            if stage.get("phase_prefix"):
                copied["phase"] = f"{stage['phase_prefix']}_{copied['phase']}"
            combined_ops.append(copied)
        stage_gap = parse_latency_to_ns(stage.get("stage_gap", 0))
        if stage_gap > 0 and combined_ops and s_idx + 1 < len(stages):
            combined_ops[-1]["idle_gap_ns"] = stage_gap

    return _finalize_schedule(
        combined_ops,
        source="pipeline:" + "+".join(stage_names),
        model_meta={
            "name": spec.get("name", "pipeline:" + "+".join(stage_names)),
            "stages": stage_names,
            "num_hidden_layers_simulated": len(stage_names),
        },
        inference_meta={
            "phase": "pipeline",
            "precision": spec.get("precision", "mixed"),
            "prompt_len": 0,
            "decode_tokens": len(combined_ops),
            "scale_factor": 1.0,
        },
    )


register_schedule_builder("synthetic", _build_synthetic_schedule)
register_schedule_builder("ai_kernel", _build_ai_kernel_schedule)
register_schedule_builder("ai_inference", _build_ai_inference_schedule)
register_schedule_builder("custom_op", _build_custom_op_schedule)
register_schedule_builder("pipeline", _build_pipeline_schedule)


def resolve_schedule(workload_spec, *, role="npu", profile=None, num_blocks=20, config_path=None):
    """Resolve any workload spec dict into a canonical validated ``schedule_v1`` dict."""
    if isinstance(workload_spec, str):
        workload_spec = {"type": workload_spec}
    if not isinstance(workload_spec, dict):
        raise ValueError("workload_spec must be a string or object")
    wtype = workload_spec.get("type", "synthetic")
    builder = SCHEDULE_BUILDERS.get(wtype)
    if builder is None:
        valid = ", ".join(sorted(SCHEDULE_BUILDERS))
        raise ValueError(f"no schedule builder for workload type {wtype!r} (available: {valid})")
    return builder(
        workload_spec,
        role=role,
        profile=profile,
        num_blocks=num_blocks,
        config_path=config_path,
    )


def compute_initiator_windows(
    base_addr,
    total_span_bytes,
    *,
    cache_line_size=REQUEST_BYTES,
    window_align=DEFAULT_WINDOW_ALIGN,
):
    """Partition ``[base_addr, base_addr + total_span_bytes)`` into 4 aligned windows."""
    if window_align % cache_line_size != 0 or window_align % 64 != 0:
        raise ValueError("window_align must be a multiple of cache_line_size and 64")
    if base_addr % window_align != 0:
        raise ValueError(f"base_addr {hex(base_addr)} must be {window_align}-byte aligned")
    min_window = max(window_align * 4, 16384)  # >= 16 KiB per window
    if total_span_bytes < 4 * min_window:
        raise ValueError(
            f"window span ({total_span_bytes} bytes) too small (minimum {4 * min_window} bytes)"
        )
    usable = (total_span_bytes // window_align) * window_align
    weight_size = max(min_window, (int(usable * 0.50) // window_align) * window_align)
    kv_size = max(min_window, (int(usable * 0.20) // window_align) * window_align)
    act_size = max(min_window, (int(usable * 0.15) // window_align) * window_align)
    out_size = ((usable - weight_size - kv_size - act_size) // window_align) * window_align
    if out_size < min_window:
        raise ValueError("insufficient aligned space for all 4 schedule windows")

    weight_base = base_addr
    act_base = weight_base + weight_size
    kv_base = act_base + act_size
    output_base = kv_base + kv_size
    return {
        "weight_base": weight_base,
        "weight_window_size": weight_size,
        "act_base": act_base,
        "act_window_size": act_size,
        "kv_base": kv_base,
        "kv_window_size": kv_size,
        "output_base": output_base,
        "output_window_size": out_size,
        "required_memory_bytes": output_base + out_size,
    }


def apply_reuse_mode(schedule, reuse_mode="stream"):
    """Apply address reuse reset flags to a schedule dict.

    - ``stream`` (default): monotonic cursor advancement across windows (legacy behavior).
    - ``reuse``: resets weight & KV-read cursors on repeating tiles/tokens so caches
      observe realistic temporal locality (shared weights across tiles and across
      autoregressive decode tokens; shared K/V sequence across attention tiles).
    """
    if reuse_mode not in REUSE_MODES:
        raise ValueError(
            f"unsupported reuse_mode {reuse_mode!r} (expected one of: {', '.join(REUSE_MODES)})"
        )
    if reuse_mode == "stream":
        return schedule
    updated = json.loads(json.dumps(schedule))
    ops = updated["ops"]
    prev_step = None
    prev_phase = None
    for idx, op in enumerate(ops):
        flags = int(op.get("reset_flags", 0))
        op_name = op.get("op_name", "")
        if op_name in ("convolution", "gemm", "attention", "rnn"):
            # Each output tile reloads filter weights / B-matrix / K,V sequence.
            flags |= RESET_WEIGHT | RESET_KV_READ
        elif op_name in ("dsp_block", "mcu_control", "npu_stream"):
            # Periodic DSP/MCU blocks revisit their hot working buffer.
            flags |= RESET_ACT
        else:
            # SLM transformer pass: reset weight/KV cursors at each new prefill/decode step.
            step = op.get("step", 0)
            phase = op.get("phase", "")
            if idx == 0 or step != prev_step or phase != prev_phase:
                flags |= RESET_WEIGHT | RESET_KV_READ
            prev_step = step
            prev_phase = phase
        op["reset_flags"] = flags
    updated.setdefault("inference", {})["reuse_mode"] = reuse_mode
    return updated


def write_schedule_tsv(
    schedule,
    output_path,
    *,
    max_outstanding_override=None,
    request_spacing_ns_override=None,
    reuse_mode=None,
):
    """Write canonical 17-column ``schedule_v1`` TSV for C++ ``SlmInitiator``."""
    validate_schedule(schedule)
    if reuse_mode is not None:
        schedule = apply_reuse_mode(schedule, reuse_mode)
    path = pathlib.Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "op_id\tphase\tlayer\tstep\top_name\tweight_reads\tactivation_reads\t"
        "kv_reads\toutput_writes\tkv_writes\tcompute_delay_ns\trequest_size\t"
        "stride\tmax_outstanding\trequest_spacing_ns\tidle_gap_ns\treset_flags\n"
    )
    lines = [header]
    for op in schedule["ops"]:
        mo = max_outstanding_override if max_outstanding_override is not None else op["max_outstanding"]
        rs = request_spacing_ns_override if request_spacing_ns_override is not None else op["request_spacing_ns"]
        idle = int(op.get("idle_gap_ns", 0))
        rflags = int(op.get("reset_flags", 0))
        lines.append(
            f"{op['op_id']}\t{op['phase']}\t{op['layer']}\t{op['step']}\t{op['op_name']}\t"
            f"{op['weight_reads']}\t{op['activation_reads']}\t{op['kv_reads']}\t"
            f"{op['output_writes']}\t{op['kv_writes']}\t{op['compute_delay_ns']}\t"
            f"{op['request_size']}\t{op['stride']}\t{int(mo)}\t{int(rs)}\t{idle}\t{rflags}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path
