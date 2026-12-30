#!/usr/bin/env python3
# Copyright (c) 2026 Hugh Wang
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer; redistributions in binary
# form must reproduce the above copyright notice, this list of conditions and
# the following disclaimer in the documentation and/or other materials
# provided with the distribution; neither the name of the copyright holders
# nor the names of its contributors may be used to endorse or promote products
# derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Run the closed-loop DSP memory prototype against a gem5 memory model."""

import argparse
import json
import os
import sys
from math import gcd

import m5
from m5.objects import (
    AddrRange,
    DspInitiator,
    McuInitiator,
    NpuInitiator,
    TrafficRunCoordinator,
    Root,
    SrcClockDomain,
    System,
    VoltageDomain,
)
from m5.util.convert import toMemorySize

from caches import (
    attach_initiator_cache,
    attach_shared_caches,
    build_caches_for_traffic_classes,
    collect_cache_metrics,
    normalize_caches_config,
)
from experiment_config import apply_manifest, load_manifest, resolved_manifest
from interconnects import (
    CreditBasedChipletInterconnect,
    NaiveChipletInterconnect,
    NoncoherentXBarInterconnect,
)
from memory_targets import (
    HBM2Target,
    SimpleMemoryTarget,
    SingleChannelDDR3Target,
    SingleChannelDDR4Target,
    SingleChannelDDR5Target,
)
from metrics import MemoryMetricBundle, write_metric_outputs
from scheduler import (
    REUSE_MODES,
    SCHEDULE_ENGINES,
    compute_initiator_windows,
    parse_latency_to_ns,
    resolve_schedule,
    write_schedule_tsv,
)
from slm_workloads import (
    SLM_PHASES,
    SLM_PRECISIONS,
    SLM_VERIFY_MODES,
    build_qwen_schedule,
    compute_slm_window_layout,
    load_slm_schedule,
    write_slm_schedule_tsv,
)
from system_builder import (
    instantiate_custom_topology,
    normalize_system_spec,
    profiles_from_system_spec,
)
from workloads import CONFIGURATIONS, KERNELS, ROLES, WORKLOADS, resolve_profiles


def positive_int(value):
    parsed = int(value, 0)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value):
    parsed = int(value, 0)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON runtime experiment manifest")
    parser.add_argument("--memory", choices=("simple", "ddr3", "ddr4", "ddr5", "hbm2"),
                        default="simple")
    parser.add_argument(
        "--connection",
        choices=(
            "xbar",
            "chiplet_naive",
            "chiplet_custom",
            "custom",
            "chiplet_star",
            "chiplet_mesh",
        ),
        default="xbar",
    )
    parser.add_argument("--mem-size", default="16MiB")
    parser.add_argument("--simple-latency", default="30ns")
    parser.add_argument("--simple-bandwidth", default="12.8GiB/s")
    parser.add_argument("--sys-clock", default="1GHz")
    parser.add_argument("--request-size", type=positive_int, default=64)
    parser.add_argument("--reads-per-block", type=positive_int, default=8)
    parser.add_argument("--writes-per-block", type=positive_int, default=8)
    parser.add_argument("--request-spacing", default="1ns")
    parser.add_argument("--compute-delay", default="100ns")
    parser.add_argument("--idle-gap", default="1us")
    parser.add_argument("--max-outstanding", type=positive_int, default=1)
    parser.add_argument("--num-blocks", type=positive_int, default=20,
                        help="Blocks processed by each Configuration A initiator")
    parser.add_argument("--input-base", type=nonnegative_int, default=0x1000)
    parser.add_argument("--output-base", type=nonnegative_int, default=0x8000)
    parser.add_argument("--cache-line-size", type=positive_int, default=64)
    parser.add_argument("--timeout", default="10ms",
                        help="Maximum simulated wait for request progress per initiator")
    parser.add_argument("--summary", default="dsp_summary.json")
    parser.add_argument("--metrics-json", default="memory_metrics.json")
    parser.add_argument("--metrics-csv", default="memory_metrics.csv")
    parser.add_argument("--workload", choices=WORKLOADS, default="synthetic")
    parser.add_argument("--kernel", choices=KERNELS)
    parser.add_argument("--slm-schedule", help="Optional pre-extracted slm_schedule_v1 JSON path")
    parser.add_argument("--slm-model", default="qwen2.5-0.5b",
                        help="Qwen SLM model preset name (for --workload=ai_inference)")
    parser.add_argument("--slm-phase", choices=SLM_PHASES, default="prefill_decode")
    parser.add_argument("--slm-precision", choices=SLM_PRECISIONS, default="int4")
    parser.add_argument("--slm-prompt-len", type=positive_int, default=128)
    parser.add_argument("--slm-decode-tokens", type=nonnegative_int, default=8)
    parser.add_argument("--slm-layers", type=positive_int, default=2)
    parser.add_argument("--slm-include-lm-head", action="store_true")
    parser.add_argument("--slm-scale-factor", type=float, default=1.0)
    parser.add_argument("--verify-mode", choices=SLM_VERIFY_MODES, default="sampled")
    parser.add_argument("--reuse-mode", choices=REUSE_MODES, default="stream",
                        help="Address reuse mode for unified scheduler: stream or reuse")
    parser.add_argument("--engine", choices=SCHEDULE_ENGINES, default="auto",
                        help="Initiator engine: auto, legacy, or unified schedule")
    parser.add_argument("--configuration", choices=CONFIGURATIONS,
                        default="config_a")
    parser.add_argument("--agents", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.initiator_configs = {}
    args.interconnect_options = {}
    args.caches_config = None
    args.instantiated_caches = []
    args.config_manifest = {}
    args.slm_options = {}
    args.resolved_slm_meta = None
    args.system_spec = None
    args.normalized_system_spec = None
    # Standalone command lines use the same synthetic workload default as
    # manifests. Previously this was initialized only while loading a manifest.
    args.workload_type = args.workload
    args.workload_size = "default"
    return args


def profiles_for_args(args):
    overrides = {role: dict(args.initiator_configs.get(role, {}))
                 for role in ROLES}
    if args.agents and not args.config:
        from experiment_config import _legacy_agents
        workload, overrides = _legacy_agents(args.agents)
        args.workload_type = workload["type"]
        args.kernel = workload.get("kernel")
    if not args.config and args.workload_type == "synthetic":
        overrides["dsp"].update(
            request_size=args.request_size,
            burst_count=args.reads_per_block,
            read_burst_count=args.reads_per_block,
            write_burst_count=args.writes_per_block,
            request_spacing=args.request_spacing,
            compute_delay=args.compute_delay,
            idle_gap=args.idle_gap,
            max_outstanding=args.max_outstanding,
            input_base=args.input_base,
            output_base=args.output_base,
        )
    for role in ROLES:
        overrides[role].pop("num_blocks", None)
        overrides[role].pop("traffic_class", None)
        overrides[role].pop("reuse_mode", None)
    size = getattr(args, "workload_size", None)
    preset = None if size in (None, "", "default") else size
    return resolve_profiles(args.workload_type, args.kernel, overrides, preset=preset)


def fits_hbm2_stripe(start, request_size, steps):
    stripe = HBM2Target.interleave_bytes
    offsets = {start % stripe}
    for stride, count in steps:
        # Check one cycle of offsets at most, even for long workloads.
        period = stripe // gcd(stripe, stride)
        offsets = {(offset + index * stride) % stripe
                   for offset in offsets for index in range(min(count, period))}
    return max(offsets) + request_size <= stripe


class _CustomInterconnectMetadata:
    def __init__(self, metadata):
        self.metadata = metadata


def _uses_custom_system(args):
    manifest = getattr(args, "config_manifest", None) or {}
    return (
        args.configuration == "custom"
        or getattr(args, "system_spec", None) is not None
        or "system" in manifest
    )


def _parse_latency_ns(value):
    if isinstance(value, (int, float)):
        return max(1, int(round(value)))
    text = str(value).strip().lower()
    if text.endswith("ns"):
        return max(1, int(round(float(text[:-2]))))
    if text.endswith("ps"):
        return max(1, int(round(float(text[:-2]) / 1000.0)))
    if text.endswith("us"):
        return max(1, int(round(float(text[:-2]) * 1000.0)))
    if text.endswith("ms"):
        return max(1, int(round(float(text[:-2]) * 1_000_000.0)))
    raise ValueError(f"unsupported latency string for SLM request_spacing: {value!r}")


def _resolve_schedule_path(raw_path, config_path=None):
    if os.path.isabs(raw_path) and os.path.exists(raw_path):
        return raw_path
    candidates = [raw_path]
    if config_path:
        candidates.append(os.path.join(os.path.dirname(os.path.abspath(config_path)), raw_path))
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    candidates.append(os.path.join(repo_root, raw_path))
    for candidate in candidates:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)
    raise ValueError(f"SLM schedule file not found: {raw_path!r}")


def resolve_slm_runtime(args, memory_size):
    opts = dict(getattr(args, "slm_options", {}) or {})
    schedule_path = opts.get("schedule", getattr(args, "slm_schedule", None))
    verify_mode = opts.get("verify_mode", getattr(args, "verify_mode", "sampled"))
    if verify_mode not in SLM_VERIFY_MODES:
        raise ValueError(
            f"unsupported SLM verify_mode {verify_mode!r} "
            f"(expected one of: {', '.join(SLM_VERIFY_MODES)})"
        )
    if schedule_path:
        resolved_path = _resolve_schedule_path(schedule_path, getattr(args, "config", None))
        schedule = load_slm_schedule(resolved_path)
    else:
        schedule = build_qwen_schedule(
            model=opts.get("model", getattr(args, "slm_model", "qwen2.5-0.5b")),
            phase=opts.get("phase", getattr(args, "slm_phase", "prefill_decode")),
            prompt_len=int(opts.get("prompt_len", getattr(args, "slm_prompt_len", 128))),
            decode_tokens=int(opts.get("decode_tokens", getattr(args, "slm_decode_tokens", 8))),
            precision=opts.get("precision", getattr(args, "slm_precision", "int4")),
            activation_precision=opts.get("activation_precision", "fp16"),
            kv_precision=opts.get("kv_precision", "fp16"),
            num_layers=int(opts.get("num_layers", getattr(args, "slm_layers", 2))),
            include_lm_head=bool(opts.get("include_lm_head", getattr(args, "slm_include_lm_head", False))),
            on_chip_sram_bytes=int(opts.get("on_chip_sram_bytes", 524_288)),
            peak_flops=int(opts.get("peak_flops", 1_000_000_000_000)),
            scale_factor=float(opts.get("scale_factor", getattr(args, "slm_scale_factor", 1.0))),
        )
    windows = compute_slm_window_layout(
        memory_size,
        cache_line_size=args.cache_line_size,
    )
    meta = {
        "model": schedule["model"]["name"],
        "phase": schedule["inference"]["phase"],
        "precision": schedule["inference"]["precision"],
        "prompt_len": schedule["inference"]["prompt_len"],
        "decode_tokens": schedule["inference"]["decode_tokens"],
        "num_layers": schedule["model"]["num_hidden_layers_simulated"],
        "scale_factor": schedule["inference"]["scale_factor"],
        "verify_mode": verify_mode,
        "num_ops": schedule["summary"]["num_ops"],
    }
    if schedule_path:
        meta["schedule"] = schedule_path
    return schedule, windows, meta


def _uses_schedule_engine(args, role):
    engine = getattr(args, "engine", "auto")
    if engine == "schedule":
        return True
    if engine == "legacy":
        if role == "npu" and args.workload_type in ("ai_inference", "pipeline", "custom_op"):
            raise ValueError(f"workload={args.workload_type!r} requires unified schedule engine")
        return False
    return role == "npu" and args.workload_type in ("ai_inference", "pipeline", "custom_op")


def _resolve_role_schedule(args, role, profile, blocks):
    if role == "npu" and args.workload_type in ("ai_inference", "pipeline", "custom_op"):
        if args.workload_type == "ai_inference":
            schedule, _, slm_meta = resolve_slm_runtime(args, toMemorySize(args.mem_size))
            return schedule, slm_meta
        wspec = {"type": args.workload_type, **(getattr(args, "slm_options", {}) or {})}
        schedule = resolve_schedule(
            wspec, role=role, profile=profile, num_blocks=blocks,
            config_path=getattr(args, "config", None),
        )
        verify_mode = wspec.get("verify_mode", getattr(args, "verify_mode", "sampled"))
        meta = {
            "model": schedule["model"]["name"],
            "phase": schedule["inference"]["phase"],
            "verify_mode": verify_mode,
            "num_ops": schedule["summary"]["num_ops"],
        }
        return schedule, meta

    wspec = {"type": "synthetic"}
    if role == "npu" and args.workload_type == "ai_kernel":
        wspec = {"type": "ai_kernel", "kernel": args.kernel}
        if getattr(args, "workload_size", "default") not in (None, "", "default"):
            wspec["size"] = args.workload_size
    schedule = resolve_schedule(
        wspec, role=role, profile=profile, num_blocks=blocks,
        config_path=getattr(args, "config", None),
    )
    meta = {
        "model": schedule["model"]["name"],
        "phase": schedule["inference"]["phase"],
        "verify_mode": getattr(args, "verify_mode", "sampled"),
        "num_ops": schedule["summary"]["num_ops"],
    }
    return schedule, meta


def _allocate_scheduled_windows(args, scheduled_roles, memory_size):
    base = 0x100000
    if len(scheduled_roles) == 1:
        return {scheduled_roles[0]: compute_slm_window_layout(memory_size, cache_line_size=args.cache_line_size)}
    avail = memory_size - base
    if avail <= 0:
        raise ValueError(f"mem_size ({memory_size} bytes) too small for scheduled roles")
    align = 0x1000
    per_role = ((avail // len(scheduled_roles)) // align) * align
    windows_by_role = {}
    cursor = base
    for role in scheduled_roles:
        win = compute_initiator_windows(
            cursor, per_role, cache_line_size=args.cache_line_size, window_align=align
        )
        windows_by_role[role] = win
        cursor += per_role
    return windows_by_role


def validate(args):
    if args.configuration not in CONFIGURATIONS:
        raise ValueError("unsupported hardware configuration")
    if args.workload_type not in WORKLOADS:
        raise ValueError("unknown workload type")
    if args.workload_type == "ai_kernel" and args.kernel not in KERNELS:
        raise ValueError("AI-kernel workload requires a supported kernel")
    if args.workload_type in ("synthetic", "ai_inference", "pipeline", "custom_op") and args.kernel:
        raise ValueError("kernel can only be set for an AI-kernel workload")
    if args.connection == "direct":
        raise ValueError("Configuration A has multiple initiators; select an interconnect")

    if _uses_custom_system(args):
        builder_manifest = dict(getattr(args, "config_manifest", None) or {})
        builder_manifest["configuration"] = args.configuration
        builder_manifest["memory"] = args.memory
        builder_manifest["mem_size"] = args.mem_size
        builder_manifest["cache_line_size"] = args.cache_line_size
        builder_manifest["num_blocks"] = args.num_blocks
        workload_dict = {"type": args.workload_type}
        if args.kernel:
            workload_dict["kernel"] = args.kernel
        if getattr(args, "workload_size", "default") not in (None, "", "default"):
            workload_dict["size"] = args.workload_size
        builder_manifest["workload"] = workload_dict
        if getattr(args, "system_spec", None) is not None and "system" not in builder_manifest:
            builder_manifest["system"] = args.system_spec
        memory_size = toMemorySize(args.mem_size)
        args.normalized_system_spec = normalize_system_spec(
            builder_manifest,
            cache_line_size=args.cache_line_size,
            mem_size_bytes=memory_size,
            memory_type=args.memory,
        )
        return profiles_from_system_spec(args.normalized_system_spec)

    if args.connection in ("chiplet_custom", "custom"):
        raise ValueError(
            f"connection={args.connection!r} requires configuration='custom' "
            "or a 'system' manifest specification"
        )

    memory_size = toMemorySize(args.mem_size)
    if getattr(args, "caches_config", None) == "auto":
        args.caches_config = build_caches_for_traffic_classes(args.initiator_configs)
    elif getattr(args, "caches_config", None) is not None:
        args.caches_config = normalize_caches_config(args.caches_config, ROLES)
    profiles = profiles_for_args(args)
    scheduled_roles = [r for r in profiles if _uses_schedule_engine(args, r)]
    scheduled_windows = (
        _allocate_scheduled_windows(args, scheduled_roles, memory_size)
        if scheduled_roles else {}
    )
    occupied = []
    for name, profile in profiles.items():
        blocks = int(args.initiator_configs.get(name, {}).get(
            "num_blocks", profile.work_blocks or args.num_blocks))
        if blocks <= 0:
            raise ValueError(f"{name}: num_blocks must be positive")
        if name in scheduled_windows:
            schedule, slm_meta = _resolve_role_schedule(args, name, profile, blocks)
            if name == "npu":
                args.resolved_slm_meta = slm_meta
            windows = scheduled_windows[name]
            for op in schedule["ops"]:
                if op["request_size"] > args.cache_line_size or args.cache_line_size % op["request_size"]:
                    raise ValueError(f"{name} scheduled op {op['op_id']}: request_size must divide cache_line_size")
                if args.memory == HBM2Target.stable_name and op["request_size"] > HBM2Target.interleave_bytes:
                    raise ValueError(
                        f"{name} scheduled op {op['op_id']}: HBM2 requests must fit within a single "
                        f"{HBM2Target.interleave_bytes}-byte stripe"
                    )
            slm_ranges = [
                (windows["weight_base"], windows["weight_base"] + windows["weight_window_size"]),
                (windows["act_base"], windows["act_base"] + windows["act_window_size"]),
                (windows["kv_base"], windows["kv_base"] + windows["kv_window_size"]),
                (windows["output_base"], windows["output_base"] + windows["output_window_size"]),
            ]
            for start, end in slm_ranges:
                if end > memory_size:
                    raise ValueError(f"{name}: scheduled memory windows exceed mem_size")
                for other_start, other_end, owner in occupied:
                    if start < other_end and other_start < end:
                        raise ValueError(f"{name}: scheduled memory window overlaps {owner}")
                occupied.append((start, end, name))
            continue
        if profile.request_size > args.cache_line_size:
            raise ValueError(f"{name}: request size cannot exceed cache-line size")
        if args.cache_line_size % profile.request_size:
            raise ValueError(f"{name}: request size must divide cache-line size")
        if profile.stride < profile.request_size:
            raise ValueError(f"{name}: stride must cover request size")
        streams = {"convolution": 2, "gemm": 2,
                   "attention": 3, "rnn": 3}.get(profile.traffic_style, 1)
        bases = [profile.input_base, profile.aux_base, profile.state_base][:streams]
        if any(base % args.cache_line_size for base in bases + [profile.output_base]):
            raise ValueError(f"{name}: data-region bases must be cache-line aligned")
        if profile.traffic_style in KERNELS:
            configured_reads = [profile.input_reads_per_block,
                                profile.aux_reads_per_block,
                                profile.state_reads_per_block][:streams]
            if any(configured_reads):
                if sum(configured_reads) != profile.reads_per_block:
                    raise ValueError(f"{name}: per-stream read counts must sum to reads_per_block")
                stream_counts = configured_reads
            else:
                stream_counts = [
                    (profile.reads_per_block + streams - 1 - index) // streams
                    for index in range(streams)
                ]
            counts = stream_counts + [profile.writes_per_block]
            block_steps = ((profile.region_size, blocks),)
            request_stride = profile.stride
        else:
            counts = [blocks * profile.reads_per_block,
                      blocks * profile.writes_per_block]
            block_steps = ()
            request_stride = profile.request_size
        ranges = []
        for start, count in zip(bases + [profile.output_base], counts):
            steps = block_steps + ((request_stride, count),)
            end = start
            if count:
                end += profile.request_size + sum((n - 1) * stride for stride, n in steps)
            if (args.memory == HBM2Target.stable_name and count > 0
                    and not fits_hbm2_stripe(start, profile.request_size, steps)):
                raise ValueError(f"{name}: HBM2 requests must fit within a single "
                                 f"{HBM2Target.interleave_bytes}-byte stripe")
            ranges.append((start, end))
        for index, (start, end) in enumerate(ranges):
            if end > memory_size:
                raise ValueError(f"{name}: memory range does not contain workload regions")
            for other_start, other_end in ranges[:index]:
                if start < other_end and other_start < end:
                    raise ValueError(f"{name}: data regions overlap")
            for other_start, other_end, owner in occupied:
                if start < other_end and other_start < end:
                    raise ValueError(f"{name}: data region overlaps {owner}")
            occupied.append((start, end, name))
    return profiles


def build_system(args):
    memory_range = AddrRange(args.mem_size)
    system = System(mem_mode="timing", mem_ranges=[memory_range])
    system.voltage_domain = VoltageDomain()
    system.clk_domain = SrcClockDomain(
        clock=args.sys_clock, voltage_domain=system.voltage_domain
    )

    if args.memory == "simple":
        target = SimpleMemoryTarget(system, memory_range, args.simple_latency,
                                    args.simple_bandwidth)
        memory_settings = (
            f"SimpleMemory latency={args.simple_latency}, "
            f"bandwidth={args.simple_bandwidth}"
        )
    elif args.memory == "ddr3":
        target = SingleChannelDDR3Target(system, memory_range)
        memory_settings = "MemCtrl + DDR3_1600_8x8, channels=1"
    elif args.memory == "ddr4":
        target = SingleChannelDDR4Target(system, memory_range)
        memory_settings = "MemCtrl + DDR4_2400_8x8, channels=1"
    elif args.memory == "ddr5":
        target = SingleChannelDDR5Target(system, memory_range)
        memory_settings = "MemCtrl + DDR5_4400_4x8, channels=1"
    else:
        target = HBM2Target(system, memory_range)
        memory_settings = "HBMCtrl + HBM_2000_4H_1x64, pseudo_channels=2"
    target.attach_monitor()
    if _uses_custom_system(args):
        profiles = validate(args)
        summary_dir = getattr(m5.options, "outdir", os.getcwd())
        enabled, topology_meta = instantiate_custom_topology(
            system,
            args.normalized_system_spec,
            target,
            args.cache_line_size,
            args.timeout,
            summary_dir,
            args.summary,
            args.memory,
            memory_settings,
            connection_name=args.connection,
        )
        return (
            system,
            memory_settings,
            target,
            profiles,
            enabled,
            _CustomInterconnectMetadata(topology_meta),
        )
    initiator_classes = {
        "dsp": DspInitiator,
        "npu": NpuInitiator,
        "mcu": McuInitiator,
    }
    enabled = list(ROLES)
    profiles = validate(args)
    summary_dir = getattr(m5.options, "outdir", os.getcwd())
    coordinator = TrafficRunCoordinator(expected_agents=len(enabled))
    system.coordinator = coordinator
    scheduled_roles = [r for r in enabled if _uses_schedule_engine(args, r)]
    scheduled_windows = (
        _allocate_scheduled_windows(args, scheduled_roles, toMemorySize(args.mem_size))
        if scheduled_roles else {}
    )
    for name in enabled:
        profile = profiles[name]
        role_options = args.initiator_configs.get(name, {})
        blocks = int(role_options.get(
            "num_blocks", profile.work_blocks or args.num_blocks))
        if name in scheduled_windows:
            from m5.objects import SlmInitiator

            schedule, slm_meta = _resolve_role_schedule(args, name, profile, blocks)
            if name == "npu":
                args.resolved_slm_meta = slm_meta
            windows = scheduled_windows[name]
            mo_override = role_options.get("max_outstanding")
            rs_override = (
                parse_latency_to_ns(role_options["request_spacing"], allow_zero=False)
                if "request_spacing" in role_options else None
            )
            tsv_path = os.path.abspath(os.path.join(summary_dir, f"{name}_ops.tsv"))
            reuse_mode = role_options.get(
                "reuse_mode",
                (getattr(args, "slm_options", {}) or {}).get(
                    "reuse_mode", getattr(args, "reuse_mode", "stream")
                ),
            )
            write_schedule_tsv(
                schedule,
                tsv_path,
                max_outstanding_override=mo_override,
                request_spacing_ns_override=rs_override,
                reuse_mode=reuse_mode,
            )
            summary_dest = os.path.abspath(
                (args.summary if os.path.isabs(args.summary) else
                 os.path.join(summary_dir, args.summary)) if name == "dsp" else
                os.path.join(summary_dir, f"{name}_summary.json")
            )
            slm_kwargs = dict(
                schedule_path=tsv_path,
                weight_base=windows["weight_base"],
                weight_window_size=windows["weight_window_size"],
                act_base=windows["act_base"],
                act_window_size=windows["act_window_size"],
                kv_base=windows["kv_base"],
                kv_window_size=windows["kv_window_size"],
                output_base=windows["output_base"],
                output_window_size=windows["output_window_size"],
                request_size=profile.request_size,
                cache_line_size=args.cache_line_size,
                max_outstanding=int(mo_override) if mo_override is not None else profile.max_outstanding,
                request_spacing=role_options.get("request_spacing", profile.request_spacing),
                payload_seed=int(role_options.get("payload_seed", profile.payload_seed)),
                verify_mode=slm_meta["verify_mode"],
                timeout=args.timeout,
                summary_path=summary_dest,
                backend=args.memory,
                connection=args.connection,
                memory_settings=memory_settings,
                crossbar_settings="none",
                model_name=str(slm_meta["model"]),
                phase_mode=str(slm_meta["phase"]),
            )
            if coordinator is not None:
                slm_kwargs["coordinator"] = coordinator
            setattr(system, name, SlmInitiator(**slm_kwargs))
            continue
        cls = initiator_classes[name]
        init_kwargs = dict(
            request_size=profile.request_size,
            reads_per_block=profile.reads_per_block,
            writes_per_block=profile.writes_per_block,
            input_reads_per_block=profile.input_reads_per_block,
            aux_reads_per_block=profile.aux_reads_per_block,
            state_reads_per_block=profile.state_reads_per_block,
            request_spacing=profile.request_spacing,
            compute_delay=profile.compute_delay,
            idle_gap=profile.idle_gap,
            max_outstanding=profile.max_outstanding,
            num_blocks=blocks,
            input_base=profile.input_base,
            aux_base=profile.aux_base,
            state_base=profile.state_base,
            output_base=profile.output_base,
            region_size=profile.region_size,
            stride=profile.stride,
            payload_seed=profile.payload_seed,
            cache_line_size=args.cache_line_size,
            timeout=args.timeout,
            summary_path=os.path.abspath(
                (args.summary if os.path.isabs(args.summary) else
                 os.path.join(summary_dir, args.summary)) if name == "dsp" else
                os.path.join(summary_dir, f"{name}_summary.json")
            ),
            backend=args.memory, connection=args.connection,
            memory_settings=memory_settings,
            crossbar_settings="none")
        init_kwargs["traffic_style"] = profile.traffic_style
        init_kwargs.update(
            dimension0=profile.dimension0,
            dimension1=profile.dimension1,
            dimension2=profile.dimension2,
            kernel_size=profile.kernel_size,
            heads=profile.heads,
            tile_size=profile.tile_size,
        )
        if coordinator is not None:
            init_kwargs["coordinator"] = coordinator
        setattr(system, name, cls(**init_kwargs))

    port_map = {name: (getattr(system, name).port,) for name in enabled}
    created_caches = []
    caches_cfg = getattr(args, "caches_config", None)
    if caches_cfg:
        shared_members = {
            m for sh in caches_cfg["shared"].values() for m in sh["initiators"]
        }
        for name in enabled:
            priv_spec = caches_cfg["initiators"].get(name)
            if priv_spec is not None:
                ds_ports, cnames = attach_initiator_cache(
                    system, name, port_map[name], priv_spec, args.cache_line_size,
                    add_poc=(name not in shared_members),
                )
                port_map[name] = ds_ports
                created_caches.extend(cnames)
        upstream_ports, sh_names = attach_shared_caches(
            system, port_map, caches_cfg["shared"], args.cache_line_size
        )
        created_caches.extend(sh_names)
    else:
        upstream_ports = [p for name in enabled for p in port_map[name]]
    args.instantiated_caches = created_caches

    if args.connection == "direct":
        for port in upstream_ports:
            port = target.upstream_port
        interconnect = None
    elif args.connection == "xbar":
        options = args.interconnect_options
        interconnect = NoncoherentXBarInterconnect(
            width=int(options.get("width", 16)),
            frontend_latency=int(options.get("frontend_latency", 1)),
            forward_latency=int(options.get("forward_latency", 1)),
            response_latency=int(options.get("response_latency", 1)),
        )
        interconnect.build(system)
        for port in upstream_ports:
            interconnect.xbar.cpu_side_ports = port
        interconnect.connect_downstream(target.upstream_port)
    elif args.connection == "chiplet_naive":
        options = args.interconnect_options
        interconnect = NaiveChipletInterconnect(
            width=int(options.get("width", 16)),
            frontend_latency=int(options.get("frontend_latency", 1)),
            forward_latency=int(options.get("forward_latency", 1)),
            response_latency=int(options.get("response_latency", 1)),
            link_delay=options.get("link_delay", "5ns"),
            link_bandwidth=options.get("link_bandwidth", "16GiB/s"),
            req_queue_size=int(options.get("req_queue_size", 16)),
            resp_queue_size=int(options.get("resp_queue_size", 16)),
            flow_control=options.get("flow_control", "none"),
        )
        interconnect.build(system)
        for port in upstream_ports:
            interconnect.die0_xbar.cpu_side_ports = port
        interconnect.connect_downstream(target.upstream_port)
    else:
        options = args.interconnect_options
        topology = "mesh_xy" if args.connection == "chiplet_mesh" else "star"
        interconnect = CreditBasedChipletInterconnect(
            topology=topology,
            width=int(options.get("width", 16)),
            link_latency=int(options.get("link_latency", 1)),
            router_latency=int(options.get("router_latency", 1)),
            buffer_depth=int(options.get("buffer_depth", 8)),
        )
        interconnect.build(system)
        for port in upstream_ports:
            interconnect.xbar.cpu_side_ports = port
        interconnect.connect_downstream(target.upstream_port)
    return system, memory_settings, target, profiles, enabled, interconnect


def main():
    args = arguments()
    try:
        if args.config:
            apply_manifest(args, load_manifest(args.config))
        validate(args)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    try:
        system, memory_settings, target, profiles, enabled, interconnect = build_system(args)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    root = Root(full_system=False, system=system)
    print(
        "DSP prototype: "
        f"backend={args.memory} connection={args.connection} "
        f"memory=({memory_settings})"
    )
    m5.instantiate()
    exit_event = m5.simulate()
    cause = exit_event.getCause()
    code = exit_event.getCode()
    print(f"DSP prototype exit: cause={cause!r}, code={code}")
    if cause not in ("DSP prototype completed", "all agents completed") or code != 0:
        return code if code else 1
    m5.stats.dump()
    bundle = MemoryMetricBundle(target.stable_name)
    stats_path = os.path.join(getattr(m5.options, "outdir", os.getcwd()), "stats.txt")
    metrics = bundle.collect(stats_path)
    result = {"configuration": {"memory": args.memory,
                                 "connection": args.connection,
                                 "configuration": args.configuration,
                                 "workload": {"type": args.workload_type,
                                              **({"kernel": args.kernel}
                                                 if args.kernel else {})},
                                 "initiators": enabled,
                                 "agents": enabled,
                                 "memory_target": target.metadata,
                                 "interconnect": (interconnect.metadata
                                                  if interconnect else
                                                  {"name": "direct"}),
                                 "resolved_manifest": resolved_manifest(
                                     args, profiles)},
              "initiators": {}, "agents": {},
              "memory_systems": {target.stable_name: metrics},
              "aggregate": {}, "verification_passed": True,
              "exit_reason": "all agents completed",
              "phases": ["WARMUP", "MEASURED_TRAFFIC", "DRAIN",
                         "VERIFICATION", "DONE"]}
    cache_names = list(getattr(args, "instantiated_caches", []) or [])
    if interconnect and isinstance(getattr(interconnect, "metadata", None), dict):
        cache_names.extend(interconnect.metadata.get("caches", []))
    if cache_names:
        result["caches"] = collect_cache_metrics(stats_path, cache_names)
    for name in enabled:
        output_dir = getattr(m5.options, "outdir", os.getcwd())
        summary_path = ((args.summary if os.path.isabs(args.summary) else
                         os.path.join(output_dir, args.summary)) if name == "dsp" else
                        os.path.join(output_dir, f"{name}_summary.json"))
        if os.path.exists(summary_path):
            with open(summary_path, encoding="utf-8") as stream:
                summary_data = json.load(stream)
            tc = None
            if getattr(args, "normalized_system_spec", None):
                tc = args.normalized_system_spec["initiators"].get(name, {}).get("traffic_class")
            else:
                tc = (args.initiator_configs.get(name) or {}).get("traffic_class")
            if tc and "traffic_class" not in summary_data:
                summary_data["traffic_class"] = tc
            result["initiators"][name] = summary_data
    result["agents"] = result["initiators"]
    aggregate = {"initiators": enabled, "agents": enabled,
                 "requests": {}, "payload": {},
                 "latency_ticks": {}, "verification_passed": True}
    read_count = write_count = 0
    read_latency = write_latency = 0
    for summary in result["initiators"].values():
        aggregate["verification_passed"] = bool(aggregate["verification_passed"] and
                                                  summary.get("verification_passed", 0))
        for section in ("requests", "payload"):
            for metric, value in summary.get(section, {}).items():
                if isinstance(value, (int, float)):
                    aggregate[section][metric] = aggregate[section].get(metric, 0) + value
        reads = summary.get("requests", {}).get("work_reads_completed", 0)
        writes = summary.get("requests", {}).get("work_writes_completed", 0)
        read_count += reads
        write_count += writes
        read_latency += reads * summary.get("latency_ticks", {}).get("mean_read", 0)
        write_latency += writes * summary.get("latency_ticks", {}).get("mean_write", 0)
    aggregate["latency_ticks"]["mean_read"] = read_latency / read_count if read_count else 0
    aggregate["latency_ticks"]["mean_write"] = write_latency / write_count if write_count else 0
    aggregate["latency_ticks"]["max_read"] = max(
        (s.get("latency_ticks", {}).get("max_read", 0) for s in result["initiators"].values()), default=0)
    aggregate["latency_ticks"]["max_write"] = max(
        (s.get("latency_ticks", {}).get("max_write", 0) for s in result["initiators"].values()), default=0)
    elapsed = max((s.get("measurement", {}).get("elapsed_ticks", 0)
                   for s in result["initiators"].values()), default=0)
    aggregate["measurement_interval"] = {"phase": "MEASURED_TRAFFIC",
                                          "elapsed_ticks": elapsed}
    payload = aggregate["payload"].get("bytes_read", 0) + aggregate["payload"].get("bytes_written", 0)
    aggregate["payload"]["bandwidth_GBps"] = (payload * 1e12 / elapsed / 1e9
                                                if elapsed else 0)
    result["aggregate"] = aggregate
    result["verification_passed"] = aggregate["verification_passed"]
    metrics["interval"]["start_tick"] = 0
    metrics["interval"]["end_tick"] = elapsed
    metrics["interval"]["elapsed_ticks"] = elapsed
    cache_names = list(getattr(args, "instantiated_caches", []) or [])
    if interconnect and isinstance(getattr(interconnect, "metadata", None), dict):
        cache_names.extend(interconnect.metadata.get("caches", []))
    if cache_names:
        result["caches"] = collect_cache_metrics(stats_path, cache_names)
    output_dir = getattr(m5.options, "outdir", os.getcwd())
    metrics_json = args.metrics_json if os.path.isabs(args.metrics_json) else os.path.join(output_dir, args.metrics_json)
    metrics_csv = args.metrics_csv if os.path.isabs(args.metrics_csv) else os.path.join(output_dir, args.metrics_csv)
    write_metric_outputs(metrics_json, metrics_csv, result)
    return 0


if __name__ in ("__main__", "__m5_main__"):
    sys.exit(main())
