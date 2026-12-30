"""Modular multi-initiator and multi-chiplet system builder with pluggable component adapters.

This module separates pure-Python manifest validation, topology-graph checking,
and automatic non-overlapping address allocation from gem5 SimObject instantiation.
It is safe to import in standard Python 3 without ``m5``; ``m5.objects`` is
imported lazily inside gem5 instantiation methods only.
"""

from dataclasses import fields as dataclass_fields
from math import gcd
import os
import re

from caches import (
    attach_initiator_cache,
    attach_shared_caches,
    normalize_caches_config,
    normalize_initiator_cache_spec,
)
from scheduler import (
    compute_initiator_windows,
    parse_latency_to_ns,
    resolve_schedule,
    write_schedule_tsv,
)
from slm_workloads import SLM_VERIFY_MODES
from workloads import (
    KERNELS,
    PRESET_SIZES,
    ROLES,
    WORKLOADS,
    WorkloadProfile,
    profile_for_role,
)

HBM2_INTERLEAVE_BYTES = 64
HBM2_PAIR_BYTES = 2 * HBM2_INTERLEAVE_BYTES
DEFAULT_PAGE_ALIGN = 4096
DEFAULT_MEM_SIZE_BYTES = 16 * 1024 * 1024

LATENCY_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:ps|ns|us|ms|s)$")
BANDWIDTH_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:[KMGT]i?B|[KMGT]?b)/s$")
MEM_SIZE_RE = re.compile(r"^\s*(\d+)\s*([A-Za-z]*)\s*$")

_MEM_UNITS = {
    "": 1,
    "b": 1,
    "B": 1,
    "kB": 1000,
    "KB": 1000,
    "KiB": 1024,
    "MB": 1000 ** 2,
    "MiB": 1024 ** 2,
    "GB": 1000 ** 3,
    "GiB": 1024 ** 3,
    "TB": 1000 ** 4,
    "TiB": 1024 ** 4,
}

DEFAULT_XBAR_SETTINGS = {
    "width": 16,
    "frontend_latency": 1,
    "forward_latency": 1,
    "response_latency": 1,
}

DEFAULT_LINK_SETTINGS = {
    "link_delay": "5ns",
    "link_bandwidth": "16GiB/s",
    "req_queue_size": 16,
    "resp_queue_size": 16,
    "flow_control": "none",
}

RESERVED_SYSTEM_ATTRS = frozenset({
    "clk_domain",
    "coordinator",
    "mem_mode",
    "mem_ranges",
    "memory",
    "voltage_domain",
})

ALLOWED_SYSTEM_KEYS = frozenset({
    "chiplets",
    "description",
    "initiators",
    "links",
    "memory_chiplet",
    "name",
    "shared_caches",
})

ALLOWED_LINK_KEYS = frozenset({
    "dst",
    "flow_control",
    "link_bandwidth",
    "link_delay",
    "name",
    "req_queue_size",
    "resp_queue_size",
    "src",
})

PLANNED_COMPONENT_KINDS = ("cpu", "gpu", "shub", "local_memory", "cache")

_WORKLOAD_PROFILE_FIELDS = frozenset(
    f.name for f in dataclass_fields(WorkloadProfile) if f.name != "initiator"
)

_DYNAMIC_KERNEL_OVERRIDE_KEYS = frozenset({
    "base_addr",
    "cache_line_size",
    "channels_in",
    "channels_out",
    "cin",
    "conv_stride",
    "cout",
    "element_bytes",
    "filter_size",
    "height",
    "k",
    "kernel",
    "m",
    "n",
    "peak_flops",
    "preset",
    "size",
    "stream_align",
    "tile",
    "tile_cout",
    "tile_m",
    "tile_n",
    "width",
})

_STRUCTURAL_INITIATOR_KEYS = frozenset({
    "auto_address",
    "cache",
    "chiplet",
    "kind",
    "num_blocks",
    "reads_per_block",
    "role",
    "traffic_class",
    "workload",
    "writes_per_block",
})


def _lcm(a, b):
    return abs(a * b) // gcd(a, b) if a and b else 0


def _align_up(value, alignment):
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return ((value + alignment - 1) // alignment) * alignment


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _require_identifier(label, value):
    if not isinstance(value, str) or not value or not value.isidentifier():
        raise ValueError(f"{label} must be a valid identifier string, got {value!r}")
    return value


def parse_memory_size_bytes(mem_size):
    """Parse a gem5-compatible memory size string (e.g. '16MiB', '32MiB') or int bytes."""
    if _is_int(mem_size):
        if mem_size <= 0:
            raise ValueError(f"mem_size must be positive, got {mem_size!r}")
        return mem_size
    if not isinstance(mem_size, str):
        raise ValueError(f"mem_size must be a size string or positive int, got {mem_size!r}")
    match = MEM_SIZE_RE.match(mem_size)
    if not match:
        raise ValueError(f"invalid mem_size format: {mem_size!r}")
    magnitude = int(match.group(1))
    unit = match.group(2)
    if unit not in _MEM_UNITS:
        raise ValueError(f"unsupported mem_size unit in {mem_size!r}")
    total = magnitude * _MEM_UNITS[unit]
    if total <= 0:
        raise ValueError(f"mem_size must be positive, got {mem_size!r}")
    return total


def fits_hbm2_stripe(start, request_size, steps, stripe=HBM2_INTERLEAVE_BYTES):
    """Return True iff every request in the strided access sequence stays within one 64B HBM2 stripe."""
    offsets = {start % stripe}
    for stride, count in steps:
        if count <= 0:
            continue
        period = stripe // gcd(stripe, stride) if stride > 0 else 1
        offsets = {
            (offset + index * stride) % stripe
            for offset in offsets
            for index in range(min(count, period))
        }
    return max(offsets) + request_size <= stripe


def _next_free_aligned(cursor, size, alignment, occupied):
    """Find the lowest aligned start >= cursor such that [start, start + size) overlaps no occupied interval."""
    span = max(size, alignment)
    candidate = _align_up(cursor, alignment)
    sorted_occ = sorted(occupied, key=lambda item: item[0])
    changed = True
    while changed:
        changed = False
        end = candidate + span
        for occ_start, occ_end, _ in sorted_occ:
            if candidate < occ_end and occ_start < end:
                candidate = _align_up(occ_end, alignment)
                changed = True
                break
    return candidate


class ComponentAdapter:
    """Extensible adapter contract for hardware initiators and system components.

    Future extensions (e.g., ``cpu`` with ``icache_port`` + ``dcache_port``,
    ``gpu``, ``shub``, ``local_memory``, ``cache``) subclass ``ComponentAdapter``
    and register via :func:`register_initiator_adapter` without modifying the
    topology graph validator or builder loop.
    """

    kind = ""
    participates_in_run_coordinator = True

    def validate(
        self,
        spec,
        *,
        instance_id="",
        default_workload=None,
        default_num_blocks=20,
        cache_line_size=64,
        memory_type="simple",
    ):
        """Validate and normalize a component instance spec dict (pure Python, no m5)."""
        raise NotImplementedError

    def allocate_addresses(
        self,
        spec,
        cursor,
        occupied,
        *,
        instance_id="",
        cache_line_size=64,
        memory_type="simple",
    ):
        """Optionally assign automatic non-overlapping addresses when ``spec['auto_address']`` is True.

        Returns ``(updated_spec, next_cursor)``.
        """
        updated = dict(spec)
        if not updated.get("auto_address", False):
            return updated, cursor
        footprint_size = updated.get("footprint_bytes")
        if _is_int(footprint_size) and footprint_size > 0 and "base_addr" not in updated:
            align = _lcm(DEFAULT_PAGE_ALIGN, cache_line_size)
            if memory_type == "hbm2":
                align = _lcm(align, HBM2_INTERLEAVE_BYTES)
            base = _next_free_aligned(cursor, footprint_size, align, occupied)
            updated["base_addr"] = base
            return updated, base + footprint_size
        return updated, cursor

    def address_footprint(
        self,
        spec,
        *,
        instance_id="",
        cache_line_size=64,
        memory_type="simple",
    ):
        """Return an iterable of ``(start, end)`` or ``(start, end, label)`` byte ranges."""
        raise NotImplementedError

    def instantiate(
        self,
        system,
        instance_id,
        spec,
        *,
        coordinator=None,
        cache_line_size=64,
        timeout="10ms",
        summary_dir=".",
        summary_path=None,
        memory_name="simple",
        connection_name="custom",
        memory_settings="",
        crossbar_settings="none",
    ):
        """Instantiate gem5 SimObject(s) and return ``(sim_object, request_ports)``."""
        raise NotImplementedError


def _extract_component_kind(instance_id, raw_spec):
    if not isinstance(raw_spec, dict):
        raise ValueError(f"initiator {instance_id!r}: spec must be a JSON object")
    has_role = "role" in raw_spec
    has_kind = "kind" in raw_spec
    if not has_role and not has_kind:
        raise ValueError(
            f"initiator {instance_id!r}: missing required 'role' (or 'kind') field"
        )
    role_val = raw_spec.get("role")
    kind_val = raw_spec.get("kind")
    if has_role and has_kind and role_val != kind_val:
        raise ValueError(
            f"initiator {instance_id!r}: conflicting role={role_val!r} and kind={kind_val!r}"
        )
    chosen = role_val if has_role else kind_val
    if not isinstance(chosen, str) or not chosen.strip():
        raise ValueError(
            f"initiator {instance_id!r}: role/kind must be a non-empty string, got {chosen!r}"
        )
    return chosen


def _normalize_workload_dict(raw_workload, context_label):
    if raw_workload is None:
        return {"type": "synthetic"}
    if isinstance(raw_workload, str):
        raw_workload = {"type": raw_workload}
    if not isinstance(raw_workload, dict):
        raise ValueError(f"{context_label}: workload must be a string or object")
    wtype = raw_workload.get("type", "synthetic")
    if wtype not in WORKLOADS:
        raise ValueError(f"{context_label}: unknown workload type {wtype!r}")
    if wtype in ("ai_inference", "pipeline", "custom_op"):
        return dict(raw_workload)
    unknown = set(raw_workload) - {"type", "kernel", "size", "preset"}
    if unknown:
        raise ValueError(
            f"{context_label}: unknown workload fields: {', '.join(sorted(unknown))}"
        )
    kernel = raw_workload.get("kernel")
    size = raw_workload.get("size", raw_workload.get("preset"))
    if ("size" in raw_workload and "preset" in raw_workload
            and raw_workload["size"] != raw_workload["preset"]):
        raise ValueError(f"{context_label}: conflicting workload size and preset")
    if wtype == "ai_kernel":
        if kernel not in KERNELS:
            raise ValueError(
                f"{context_label}: AI-kernel workload requires a supported kernel, got {kernel!r}"
            )
    elif kernel is not None:
        raise ValueError(f"{context_label}: kernel can only be set for an AI-kernel workload")
    if size not in (None, "", "default") and size not in PRESET_SIZES:
        raise ValueError(
            f"{context_label}: unknown workload size {size!r} "
            f"(expected one of: {', '.join(PRESET_SIZES)})"
        )
    normalized = {"type": wtype}
    if kernel is not None:
        normalized["kernel"] = kernel
    if size not in (None, "", "default"):
        normalized["size"] = size
    return normalized


def _profile_to_dict(profile):
    data = {}
    for field_info in dataclass_fields(WorkloadProfile):
        if field_info.name == "initiator":
            continue
        val = getattr(profile, field_info.name)
        if isinstance(val, tuple):
            val = list(val)
        data[field_info.name] = val
    return data


def _dict_to_profile(role, spec):
    kwargs = {}
    for field_info in dataclass_fields(WorkloadProfile):
        if field_info.name == "initiator":
            continue
        if field_info.name in spec:
            val = spec[field_info.name]
            if field_info.name in ("read_streams", "write_streams") and isinstance(val, list):
                val = tuple(val)
            kwargs[field_info.name] = val
    return WorkloadProfile(initiator=role, **kwargs)


def _stream_counts_and_steps(profile, blocks):
    streams = {"convolution": 2, "gemm": 2, "attention": 3, "rnn": 3}.get(
        profile.traffic_style, 1
    )
    bases = [profile.input_base, profile.aux_base, profile.state_base][:streams]
    if profile.traffic_style in KERNELS:
        configured_reads = [
            profile.input_reads_per_block,
            profile.aux_reads_per_block,
            profile.state_reads_per_block,
        ][:streams]
        if any(configured_reads):
            if sum(configured_reads) != profile.reads_per_block:
                raise ValueError("per-stream read counts must sum to reads_per_block")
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
        counts = [blocks * profile.reads_per_block, blocks * profile.writes_per_block]
        block_steps = ()
        request_stride = profile.request_size
    return streams, bases, counts, block_steps, request_stride


class SyntheticInitiatorAdapter(ComponentAdapter):
    """Built-in adapter for Configuration A timing initiators (DSP, NPU, MCU)."""

    participates_in_run_coordinator = True

    def __init__(self, kind, simobject_class_name):
        if kind not in ROLES:
            raise ValueError(f"SyntheticInitiatorAdapter kind must be one of {ROLES}")
        self.kind = kind
        self.simobject_class_name = simobject_class_name

    def validate(
        self,
        spec,
        *,
        instance_id="",
        default_workload=None,
        default_num_blocks=20,
        cache_line_size=64,
        memory_type="simple",
    ):
        label = f"initiator {instance_id!r}" if instance_id else f"{self.kind} initiator"
        role = _extract_component_kind(instance_id or self.kind, spec)
        if role != self.kind:
            raise ValueError(f"{label}: adapter kind mismatch ({role!r} != {self.kind!r})")

        allowed_keys = (
            _STRUCTURAL_INITIATOR_KEYS
            | _WORKLOAD_PROFILE_FIELDS
            | _DYNAMIC_KERNEL_OVERRIDE_KEYS
        )
        unknown = set(spec) - allowed_keys
        if unknown:
            raise ValueError(
                f"{label}: unknown initiator configuration fields: {', '.join(sorted(unknown))}"
            )

        chiplet = spec.get("chiplet", "die0")
        _require_identifier(f"{label} chiplet", chiplet)

        traffic_class = spec.get("traffic_class")
        if traffic_class is not None:
            if not isinstance(traffic_class, str) or not traffic_class.strip():
                raise ValueError(f"{label}: traffic_class must be a non-empty string")
            traffic_class = traffic_class.strip()

        if "auto_address" in spec:
            if not isinstance(spec["auto_address"], bool):
                raise ValueError(f"{label}: auto_address must be a boolean")
            auto_address = spec["auto_address"]
        else:
            auto_address = not ("input_base" in spec or "output_base" in spec)

        workload = _normalize_workload_dict(
            spec["workload"] if "workload" in spec else default_workload,
            label,
        )

        overrides = {
            k: v for k, v in spec.items() if k not in _STRUCTURAL_INITIATOR_KEYS
        }
        for stream_key in ("read_streams", "write_streams"):
            if stream_key in overrides and isinstance(overrides[stream_key], list):
                overrides[stream_key] = tuple(overrides[stream_key])

        if "reads_per_block" in spec and "read_burst_count" not in overrides:
            rpb = spec["reads_per_block"]
            if not _is_int(rpb) or rpb <= 0:
                raise ValueError(f"{label}: reads_per_block must be a positive integer")
            stream_sum = (
                overrides.get("input_reads_per_block", 0)
                + overrides.get("aux_reads_per_block", 0)
                + overrides.get("state_reads_per_block", 0)
            )
            if not stream_sum:
                overrides["read_burst_count"] = rpb
        if "writes_per_block" in spec and "write_burst_count" not in overrides:
            wpb = spec["writes_per_block"]
            if not _is_int(wpb) or wpb <= 0:
                raise ValueError(f"{label}: writes_per_block must be a positive integer")
            overrides["write_burst_count"] = wpb

        wtype = workload["type"]
        wkernel = workload.get("kernel")
        wsize = workload.get("size")
        is_materialized_profile = _WORKLOAD_PROFILE_FIELDS.issubset(overrides.keys())
        if (wsize is not None
                and self.kind == "npu"
                and wtype == "ai_kernel"
                and wkernel in ("convolution", "gemm")
                and "preset" not in overrides
                and "size" not in overrides
                and not is_materialized_profile):
            overrides["preset"] = wsize

        # If spec is already a fully-materialized normalized spec (re-normalization),
        # preserve its exact profile fields when dynamic kernel keys aren't reshaping it.
        dynamic_only = set(overrides) & (_DYNAMIC_KERNEL_OVERRIDE_KEYS - _WORKLOAD_PROFILE_FIELDS)
        if is_materialized_profile and not dynamic_only:
            profile = _dict_to_profile(self.kind, overrides)
        else:
            profile = profile_for_role(self.kind, workload=wtype, kernel=wkernel, **overrides)

        explicit_blocks = spec.get("num_blocks")
        if explicit_blocks is not None:
            if not _is_int(explicit_blocks) or explicit_blocks <= 0:
                raise ValueError(f"{label}: num_blocks must be a positive integer")
            blocks = explicit_blocks
        else:
            blocks = profile.work_blocks or default_num_blocks
            if not _is_int(blocks) or blocks <= 0:
                raise ValueError(f"{label}: resolved num_blocks must be a positive integer")

        if not _is_int(profile.request_size) or profile.request_size <= 0:
            raise ValueError(f"{label}: request_size must be a positive integer")
        if profile.request_size > cache_line_size:
            raise ValueError(f"{label}: request size cannot exceed cache-line size")
        if cache_line_size % profile.request_size != 0:
            raise ValueError(f"{label}: request size must divide cache-line size")
        if not _is_int(profile.stride) or profile.stride < profile.request_size:
            raise ValueError(f"{label}: stride must cover request size")
        if not _is_int(profile.max_outstanding) or profile.max_outstanding <= 0:
            raise ValueError(f"{label}: max_outstanding must be positive")
        if profile.reads_per_block <= 0 or profile.writes_per_block <= 0:
            raise ValueError(f"{label}: reads_per_block and writes_per_block must be positive")

        normalized = {
            "role": self.kind,
            "chiplet": chiplet,
            "workload": workload,
            "num_blocks": blocks,
            "auto_address": auto_address,
            "_explicit_region_size": "region_size" in spec and not spec.get("_auto_region_size", False),
            **_profile_to_dict(profile),
        }
        if traffic_class is not None:
            normalized["traffic_class"] = traffic_class
        raw_cache = spec.get("cache")
        if raw_cache == "auto":
            from qos_contracts import TRAFFIC_CLASS_PROFILES
            if not traffic_class or traffic_class not in TRAFFIC_CLASS_PROFILES:
                raise ValueError(
                    f"{label}: cache='auto' requires a recognized traffic_class "
                    f"(registered: {', '.join(sorted(TRAFFIC_CLASS_PROFILES))})"
                )
            auto_prof = TRAFFIC_CLASS_PROFILES[traffic_class].get("cache_profile")
            if auto_prof is not None:
                normalized["cache"] = normalize_initiator_cache_spec(auto_prof, f"{label}.cache")
        elif raw_cache is not None:
            normalized["cache"] = normalize_initiator_cache_spec(raw_cache, f"{label}.cache")
        return normalized

    def allocate_addresses(
        self,
        spec,
        cursor,
        occupied,
        *,
        instance_id="",
        cache_line_size=64,
        memory_type="simple",
    ):
        updated = dict(spec)
        explicit_region_size = bool(updated.pop("_explicit_region_size", False))
        if not updated.get("auto_address", False):
            return updated, cursor

        profile = _dict_to_profile(self.kind, updated)
        blocks = updated["num_blocks"]
        page_align = _lcm(DEFAULT_PAGE_ALIGN, cache_line_size)
        if memory_type == "hbm2":
            page_align = _lcm(page_align, HBM2_INTERLEAVE_BYTES)

        if profile.traffic_style in KERNELS:
            streams, _, counts, _, _ = _stream_counts_and_steps(profile, blocks)
            read_counts = counts[:streams]
            write_count = counts[-1]
            max_reqs = max([*read_counts, write_count, 1])
            min_block_span = (max_reqs - 1) * profile.stride + profile.request_size
            region_align = (
                _lcm(cache_line_size, HBM2_INTERLEAVE_BYTES)
                if memory_type == "hbm2"
                else cache_line_size
            )
            if explicit_region_size:
                region_size = profile.region_size
            else:
                region_size = _align_up(min_block_span, region_align)

            def _extent(req_count):
                if req_count <= 0:
                    return cache_line_size
                return (
                    (blocks - 1) * region_size
                    + (req_count - 1) * profile.stride
                    + profile.request_size
                )

            allocated_bases = []
            local_occ = list(occupied)
            for idx, req_count in enumerate(read_counts):
                ext = _extent(req_count)
                base = _next_free_aligned(cursor, ext, page_align, local_occ)
                allocated_bases.append(base)
                local_occ.append((base, base + ext, instance_id))
                cursor = base + ext

            out_ext = _extent(write_count)
            output_base = _next_free_aligned(cursor, out_ext, page_align, local_occ)
            cursor = output_base + out_ext

            updated["input_base"] = allocated_bases[0]
            updated["aux_base"] = allocated_bases[1] if streams >= 2 else output_base
            updated["state_base"] = allocated_bases[2] if streams >= 3 else output_base
            updated["output_base"] = output_base
            updated["region_size"] = region_size
            if isinstance(updated.get("traffic_model"), dict):
                tm = dict(updated["traffic_model"])
                tm["required_memory_bytes"] = output_base + out_ext
                updated["traffic_model"] = tm
        else:
            in_ext = blocks * profile.reads_per_block * profile.request_size
            out_ext = blocks * profile.writes_per_block * profile.request_size
            local_occ = list(occupied)
            input_base = _next_free_aligned(cursor, in_ext, page_align, local_occ)
            local_occ.append((input_base, input_base + in_ext, instance_id))
            cursor = input_base + in_ext

            output_base = _next_free_aligned(cursor, out_ext, page_align, local_occ)
            cursor = output_base + out_ext

            updated["input_base"] = input_base
            updated["output_base"] = output_base
            updated["aux_base"] = output_base
            updated["state_base"] = output_base
            if updated.get("region_size", 0) <= 0 or updated["region_size"] % cache_line_size != 0:
                updated["region_size"] = _align_up(
                    max(profile.request_size, DEFAULT_PAGE_ALIGN), cache_line_size
                )

        return updated, cursor

    def address_footprint(
        self,
        spec,
        *,
        instance_id="",
        cache_line_size=64,
        memory_type="simple",
    ):
        label = instance_id or self.kind
        clean_spec = {k: v for k, v in spec.items() if not k.startswith("_")}
        profile = _dict_to_profile(self.kind, clean_spec)
        blocks = clean_spec["num_blocks"]
        streams, bases, counts, block_steps, request_stride = _stream_counts_and_steps(
            profile, blocks
        )

        check_bases = list(bases) + [profile.output_base]
        if profile.traffic_style in KERNELS:
            check_bases.extend([profile.aux_base, profile.state_base])
        if any(not _is_int(base) or base < 0 or base % cache_line_size != 0 for base in check_bases):
            raise ValueError(f"{label}: data-region bases must be cache-line aligned")

        if profile.traffic_style in KERNELS:
            max_reqs = max([*counts, 1])
            min_span = (max_reqs - 1) * profile.stride + profile.request_size
            if profile.region_size < min_span:
                raise ValueError(
                    f"{label}: region_size ({profile.region_size}) is smaller than "
                    f"per-block stream span ({min_span})"
                )

        stream_names = (
            [f"input_stream_{i}" for i in range(streams)] + ["output_stream"]
        )
        regions = []
        for sname, start, count in zip(stream_names, bases + [profile.output_base], counts):
            steps = block_steps + ((request_stride, count),)
            end = start
            if count > 0:
                end += profile.request_size + sum((n - 1) * st for st, n in steps if n > 0)
            if (memory_type == "hbm2"
                    and count > 0
                    and not fits_hbm2_stripe(start, profile.request_size, steps)):
                raise ValueError(
                    f"{label}: HBM2 requests must fit within a single "
                    f"{HBM2_INTERLEAVE_BYTES}-byte stripe"
                )
            regions.append((start, end, sname))
        return regions

    def instantiate(
        self,
        system,
        instance_id,
        spec,
        *,
        coordinator=None,
        cache_line_size=64,
        timeout="10ms",
        summary_dir=".",
        summary_path=None,
        memory_name="simple",
        connection_name="custom",
        memory_settings="",
        crossbar_settings="none",
    ):
        import m5.objects as m5_objects

        sim_cls = getattr(m5_objects, self.simobject_class_name)
        profile = _dict_to_profile(self.kind, spec)
        blocks = int(spec["num_blocks"])
        resolved_summary = os.path.abspath(
            summary_path
            if summary_path is not None
            else os.path.join(summary_dir, f"{instance_id}_summary.json")
        )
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
            cache_line_size=cache_line_size,
            timeout=timeout,
            summary_path=resolved_summary,
            backend=memory_name,
            connection=connection_name,
            memory_settings=memory_settings,
            crossbar_settings=crossbar_settings,
            traffic_style=profile.traffic_style,
            dimension0=profile.dimension0,
            dimension1=profile.dimension1,
            dimension2=profile.dimension2,
            kernel_size=profile.kernel_size,
            heads=profile.heads,
            tile_size=profile.tile_size,
        )
        if coordinator is not None:
            init_kwargs["coordinator"] = coordinator
        sim_obj = sim_cls(**init_kwargs)
        setattr(system, instance_id, sim_obj)
        return sim_obj, (sim_obj.port,)


INITIATOR_REGISTRY = {}
REGISTERED_COMPONENT_KINDS = ()


def _refresh_registered_kinds():
    global REGISTERED_COMPONENT_KINDS
    REGISTERED_COMPONENT_KINDS = tuple(INITIATOR_REGISTRY.keys())


def register_initiator_adapter(kind, adapter, *, overwrite=False):
    """Register a :class:`ComponentAdapter` for ``kind`` in ``INITIATOR_REGISTRY``."""
    _require_identifier("component kind", kind)
    if not isinstance(adapter, ComponentAdapter):
        raise TypeError("adapter must be an instance of ComponentAdapter")
    if kind in INITIATOR_REGISTRY and not overwrite:
        raise ValueError(f"component kind {kind!r} already has a registered adapter")
    if not getattr(adapter, "kind", ""):
        adapter.kind = kind
    INITIATOR_REGISTRY[kind] = adapter
    _refresh_registered_kinds()
    return adapter


def unregister_initiator_adapter(kind):
    """Remove a registered component adapter (primarily for isolated unit testing)."""
    removed = INITIATOR_REGISTRY.pop(kind, None)
    _refresh_registered_kinds()
    return removed


def registered_component_kinds():
    """Return the tuple of currently registered component kinds."""
    return tuple(INITIATOR_REGISTRY.keys())


def get_initiator_adapter(kind):
    """Look up the adapter for ``kind``, distinguishing planned extensions from unknown kinds."""
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError(f"component kind must be a non-empty string, got {kind!r}")
    adapter = INITIATOR_REGISTRY.get(kind)
    if adapter is not None:
        return adapter
    if kind in PLANNED_COMPONENT_KINDS:
        raise ValueError(
            f"component kind {kind!r} is recognized as a planned extension "
            f"but has no registered adapter in this build "
            f"(registered kinds: {', '.join(INITIATOR_REGISTRY)})"
        )
    raise ValueError(
        f"unknown component kind {kind!r} "
        f"(registered kinds: {', '.join(INITIATOR_REGISTRY)}; "
        f"planned extensions: {', '.join(PLANNED_COMPONENT_KINDS)})"
    )


class ScheduleInitiatorAdapter(ComponentAdapter):
    """Unified schedule-driven initiator adapter for any workload on any chiplet."""

    kind = "scheduler"
    participates_in_run_coordinator = True

    _ALLOWED_KEYS = frozenset({
        "auto_address",
        "base_addr",
        "cache",
        "chiplet",
        "kind",
        "max_outstanding",
        "num_blocks",
        "payload_seed",
        "profile_role",
        "request_size",
        "request_spacing",
        "reuse_mode",
        "role",
        "traffic_class",
        "verify_mode",
        "window_bytes",
        "workload",
        "weight_base",
        "weight_window_size",
        "act_base",
        "act_window_size",
        "kv_base",
        "kv_window_size",
        "output_base",
        "output_window_size",
        "schedule_summary",
    })

    def validate(
        self,
        spec,
        *,
        instance_id="",
        default_workload=None,
        default_num_blocks=20,
        cache_line_size=64,
        memory_type="simple",
    ):
        label = f"initiator {instance_id!r}" if instance_id else "scheduler initiator"
        role = _extract_component_kind(instance_id or self.kind, spec)
        if role != self.kind:
            raise ValueError(f"{label}: adapter kind mismatch ({role!r} != {self.kind!r})")
        unknown = set(spec) - self._ALLOWED_KEYS
        if unknown:
            raise ValueError(
                f"{label}: unknown scheduler initiator fields: {', '.join(sorted(unknown))}"
            )
        chiplet = spec.get("chiplet", "die0")
        _require_identifier(f"{label} chiplet", chiplet)
        profile_role = spec.get("profile_role", "npu")
        if profile_role not in ROLES:
            raise ValueError(f"{label}: profile_role must be one of {ROLES}, got {profile_role!r}")

        workload = _normalize_workload_dict(
            spec["workload"] if "workload" in spec else default_workload,
            label,
        )
        blocks = int(spec.get("num_blocks", default_num_blocks))
        if blocks <= 0:
            raise ValueError(f"{label}: num_blocks must be positive")
        verify_mode = spec.get("verify_mode", workload.get("verify_mode", "sampled"))
        if verify_mode not in SLM_VERIFY_MODES:
            raise ValueError(
                f"{label}: verify_mode must be one of {', '.join(SLM_VERIFY_MODES)}"
            )
        # Validate schedule upfront in pure Python.
        schedule = resolve_schedule(workload, role=profile_role, num_blocks=blocks)
        request_size = int(spec.get("request_size", schedule["ops"][0]["request_size"]))
        if request_size <= 0 or request_size > cache_line_size or cache_line_size % request_size:
            raise ValueError(f"{label}: request_size must be a positive divisor of cache_line_size")
        for op in schedule["ops"]:
            if op["request_size"] > cache_line_size or cache_line_size % op["request_size"]:
                raise ValueError(f"{label}: op {op['op_id']} request_size invalid for cache_line_size")
            if memory_type == "hbm2" and op["request_size"] > HBM2_INTERLEAVE_BYTES:
                raise ValueError(
                    f"{label}: HBM2 requests must fit within a single {HBM2_INTERLEAVE_BYTES}-byte stripe"
                )

        window_bytes = parse_memory_size_bytes(spec.get("window_bytes", "4MiB"))
        has_explicit_windows = all(
            k in spec for k in ("weight_base", "act_base", "kv_base", "output_base")
        )
        auto_address = spec.get("auto_address", not has_explicit_windows)
        if not isinstance(auto_address, bool):
            raise ValueError(f"{label}: auto_address must be a boolean")

        reuse_mode = spec.get("reuse_mode", workload.get("reuse_mode", "stream"))
        if reuse_mode not in ("stream", "reuse"):
            raise ValueError(f"{label}: reuse_mode must be 'stream' or 'reuse', got {reuse_mode!r}")

        normalized = {
            "role": self.kind,
            "profile_role": profile_role,
            "chiplet": chiplet,
            "workload": workload,
            "num_blocks": blocks,
            "request_size": request_size,
            "window_bytes": window_bytes,
            "verify_mode": verify_mode,
            "reuse_mode": reuse_mode,
            "payload_seed": int(spec.get("payload_seed", 0x51)),
            "auto_address": auto_address,
            "schedule_summary": dict(schedule["summary"]),
        }
        if "max_outstanding" in spec:
            mo = int(spec["max_outstanding"])
            if mo <= 0:
                raise ValueError(f"{label}: max_outstanding must be positive")
            normalized["max_outstanding"] = mo
        if "request_spacing" in spec:
            rs = spec["request_spacing"]
            parse_latency_to_ns(rs, allow_zero=False)
            normalized["request_spacing"] = rs
        tc_val = None
        if "traffic_class" in spec and spec["traffic_class"] is not None:
            tc_val = str(spec["traffic_class"]).strip()
            normalized["traffic_class"] = tc_val
        raw_cache = spec.get("cache")
        if raw_cache == "auto":
            from qos_contracts import TRAFFIC_CLASS_PROFILES
            if not tc_val or tc_val not in TRAFFIC_CLASS_PROFILES:
                raise ValueError(
                    f"{label}: cache='auto' requires a recognized traffic_class "
                    f"(registered: {', '.join(sorted(TRAFFIC_CLASS_PROFILES))})"
                )
            auto_prof = TRAFFIC_CLASS_PROFILES[tc_val].get("cache_profile")
            if auto_prof is not None:
                normalized["cache"] = normalize_initiator_cache_spec(auto_prof, f"{label}.cache")
        elif raw_cache is not None:
            normalized["cache"] = normalize_initiator_cache_spec(raw_cache, f"{label}.cache")
        if "base_addr" in spec:
            normalized["base_addr"] = int(spec["base_addr"])
        for wk in (
            "weight_base", "weight_window_size", "act_base", "act_window_size",
            "kv_base", "kv_window_size", "output_base", "output_window_size",
        ):
            if wk in spec:
                normalized[wk] = int(spec[wk])
        return normalized

    def allocate_addresses(
        self,
        spec,
        cursor,
        occupied,
        *,
        instance_id="",
        cache_line_size=64,
        memory_type="simple",
    ):
        updated = dict(spec)
        if not updated.get("auto_address", False) and all(
            k in updated for k in ("weight_base", "act_base", "kv_base", "output_base")
        ):
            return updated, cursor
        align = _lcm(DEFAULT_PAGE_ALIGN, cache_line_size)
        if memory_type == "hbm2":
            align = _lcm(align, HBM2_INTERLEAVE_BYTES)
        span = int(updated["window_bytes"])
        start_hint = updated.get("base_addr", max(cursor, 0x100000))
        base = _next_free_aligned(start_hint, span, align, occupied)
        windows = compute_initiator_windows(
            base, span, cache_line_size=cache_line_size, window_align=align
        )
        updated.update(
            weight_base=windows["weight_base"],
            weight_window_size=windows["weight_window_size"],
            act_base=windows["act_base"],
            act_window_size=windows["act_window_size"],
            kv_base=windows["kv_base"],
            kv_window_size=windows["kv_window_size"],
            output_base=windows["output_base"],
            output_window_size=windows["output_window_size"],
        )
        return updated, windows["required_memory_bytes"]

    def address_footprint(
        self,
        spec,
        *,
        instance_id="",
        cache_line_size=64,
        memory_type="simple",
    ):
        return [
            (spec["weight_base"], spec["weight_base"] + spec["weight_window_size"], "weight_window"),
            (spec["act_base"], spec["act_base"] + spec["act_window_size"], "act_window"),
            (spec["kv_base"], spec["kv_base"] + spec["kv_window_size"], "kv_window"),
            (spec["output_base"], spec["output_base"] + spec["output_window_size"], "output_window"),
        ]

    def instantiate(
        self,
        system,
        instance_id,
        spec,
        *,
        coordinator=None,
        cache_line_size=64,
        timeout="10ms",
        summary_dir=".",
        summary_path=None,
        memory_name="simple",
        connection_name="custom",
        memory_settings="",
        crossbar_settings="none",
    ):
        from m5.objects import SlmInitiator

        schedule = resolve_schedule(
            spec["workload"],
            role=spec.get("profile_role", "npu"),
            num_blocks=int(spec["num_blocks"]),
        )
        mo_override = spec.get("max_outstanding")
        rs_override = (
            parse_latency_to_ns(spec["request_spacing"], allow_zero=False)
            if "request_spacing" in spec else None
        )
        tsv_path = os.path.abspath(os.path.join(summary_dir, f"{instance_id}_ops.tsv"))
        write_schedule_tsv(
            schedule,
            tsv_path,
            max_outstanding_override=mo_override,
            request_spacing_ns_override=rs_override,
            reuse_mode=spec.get("reuse_mode", "stream"),
        )
        resolved_summary = os.path.abspath(
            summary_path
            if summary_path is not None
            else os.path.join(summary_dir, f"{instance_id}_summary.json")
        )
        init_kwargs = dict(
            schedule_path=tsv_path,
            weight_base=spec["weight_base"],
            weight_window_size=spec["weight_window_size"],
            act_base=spec["act_base"],
            act_window_size=spec["act_window_size"],
            kv_base=spec["kv_base"],
            kv_window_size=spec["kv_window_size"],
            output_base=spec["output_base"],
            output_window_size=spec["output_window_size"],
            request_size=int(spec.get("request_size", 64)),
            cache_line_size=cache_line_size,
            max_outstanding=int(mo_override) if mo_override is not None else 16,
            request_spacing=spec.get("request_spacing", "1ns"),
            payload_seed=int(spec.get("payload_seed", 0x51)),
            verify_mode=spec.get("verify_mode", "sampled"),
            timeout=timeout,
            summary_path=resolved_summary,
            backend=memory_name,
            connection=connection_name,
            memory_settings=memory_settings,
            crossbar_settings=crossbar_settings,
            model_name=str(schedule["model"].get("name", instance_id)),
            phase_mode=str(schedule["inference"].get("phase", "schedule")),
        )
        if coordinator is not None:
            init_kwargs["coordinator"] = coordinator
        sim_obj = SlmInitiator(**init_kwargs)
        setattr(system, instance_id, sim_obj)
        return sim_obj, (sim_obj.port,)


register_initiator_adapter("dsp", SyntheticInitiatorAdapter("dsp", "DspInitiator"))
register_initiator_adapter("npu", SyntheticInitiatorAdapter("npu", "NpuInitiator"))
register_initiator_adapter("mcu", SyntheticInitiatorAdapter("mcu", "McuInitiator"))
register_initiator_adapter("scheduler", ScheduleInitiatorAdapter())


def preset_to_system_spec(
    preset_name="config_a",
    *,
    connection="xbar",
    interconnect=None,
    workload=None,
    initiators=None,
    num_blocks=None,
):
    """Translate a named hardware preset (e.g. ``'config_a'``) into a declarative ``system`` dict."""
    if preset_name != "config_a":
        raise ValueError(f"unsupported configuration preset: {preset_name!r}")
    if connection not in ("xbar", "chiplet_naive"):
        raise ValueError(
            f"preset {preset_name!r} supports 'xbar' or 'chiplet_naive' connection, got {connection!r}"
        )

    ic = dict(DEFAULT_XBAR_SETTINGS)
    if interconnect:
        for key in DEFAULT_XBAR_SETTINGS:
            if key in interconnect:
                ic[key] = interconnect[key]

    role_overrides = initiators or {}
    norm_workload = _normalize_workload_dict(workload, f"preset {preset_name!r}")
    spec_initiators = {}
    for role in ROLES:
        entry = dict(role_overrides.get(role, {}))
        entry["role"] = role
        entry.setdefault("chiplet", "die0")
        if "workload" not in entry and workload is not None:
            entry["workload"] = dict(norm_workload)
        if num_blocks is not None and "num_blocks" not in entry:
            entry["num_blocks"] = num_blocks
        # Preserve standard Configuration A deterministic addresses unless overridden.
        entry.setdefault("auto_address", False)
        spec_initiators[role] = entry

    if connection == "xbar":
        return {
            "chiplets": {"die0": dict(ic)},
            "memory_chiplet": "die0",
            "links": [],
            "initiators": spec_initiators,
        }

    link_cfg = dict(DEFAULT_LINK_SETTINGS)
    if interconnect:
        for key in DEFAULT_LINK_SETTINGS:
            if key in interconnect:
                link_cfg[key] = interconnect[key]
    return {
        "chiplets": {
            "die0": dict(ic),
            "die1": dict(ic),
        },
        "memory_chiplet": "die1",
        "links": [
            {
                "name": "chiplet_link",
                "src": "die0",
                "dst": "die1",
                **link_cfg,
            }
        ],
        "initiators": spec_initiators,
    }


def _normalize_chiplets(raw_chiplets):
    if raw_chiplets is None:
        raw_chiplets = {"die0": {}}
    if not isinstance(raw_chiplets, dict) or not raw_chiplets:
        raise ValueError("system.chiplets must be a non-empty object")
    chiplets = {}
    for chiplet_id, raw_cfg in raw_chiplets.items():
        _require_identifier("chiplet ID", chiplet_id)
        if raw_cfg is None:
            raw_cfg = {}
        if not isinstance(raw_cfg, dict):
            raise ValueError(f"chiplet {chiplet_id!r}: settings must be an object")
        unknown = set(raw_cfg) - set(DEFAULT_XBAR_SETTINGS)
        if unknown:
            raise ValueError(
                f"chiplet {chiplet_id!r}: unknown crossbar settings: {', '.join(sorted(unknown))}"
            )
        merged = {**DEFAULT_XBAR_SETTINGS, **raw_cfg}
        if not _is_int(merged["width"]) or merged["width"] <= 0:
            raise ValueError(f"chiplet {chiplet_id!r}: width must be a positive integer")
        for lat_key in ("frontend_latency", "forward_latency", "response_latency"):
            if not _is_int(merged[lat_key]) or merged[lat_key] < 0:
                raise ValueError(
                    f"chiplet {chiplet_id!r}: {lat_key} must be a non-negative integer"
                )
        chiplets[chiplet_id] = merged
    return chiplets


def _validate_and_normalize_links(raw_links, chiplets, memory_chiplet, initiator_chiplets):
    if raw_links is None:
        raw_links = []
    if not isinstance(raw_links, list):
        raise ValueError("system.links must be a list")

    normalized_links = []
    seen_names = set()
    out_edges = {cid: [] for cid in chiplets}

    for idx, raw_link in enumerate(raw_links):
        if not isinstance(raw_link, dict):
            raise ValueError(f"system.links[{idx}] must be an object")
        unknown = set(raw_link) - ALLOWED_LINK_KEYS
        if unknown:
            raise ValueError(
                f"system.links[{idx}]: unknown link fields: {', '.join(sorted(unknown))}"
            )
        src = raw_link.get("src")
        dst = raw_link.get("dst")
        if not isinstance(src, str) or src not in chiplets:
            raise ValueError(f"system.links[{idx}]: unknown src chiplet {src!r}")
        if not isinstance(dst, str) or dst not in chiplets:
            raise ValueError(f"system.links[{idx}]: unknown dst chiplet {dst!r}")

        default_name = f"link_{src}_{dst}"
        name = raw_link.get("name", default_name)
        _require_identifier(f"system.links[{idx}] name", name)
        if name in seen_names:
            raise ValueError(f"duplicate link name: {name!r}")
        if name in RESERVED_SYSTEM_ATTRS or name.startswith("xbar_"):
            raise ValueError(f"link name {name!r} collides with reserved system attributes")
        seen_names.add(name)

        if src == dst:
            raise ValueError(f"link {name!r}: self-loop cycle on chiplet {src!r}")

        link_delay = raw_link.get("link_delay", DEFAULT_LINK_SETTINGS["link_delay"])
        if not isinstance(link_delay, str) or not LATENCY_RE.match(link_delay.strip()):
            raise ValueError(
                f"link {name!r}: link_delay must be a latency string like '5ns', got {link_delay!r}"
            )
        link_bandwidth = raw_link.get("link_bandwidth", DEFAULT_LINK_SETTINGS["link_bandwidth"])
        if not isinstance(link_bandwidth, str) or not BANDWIDTH_RE.match(link_bandwidth.strip()):
            raise ValueError(
                f"link {name!r}: link_bandwidth must be a bandwidth string like '16GiB/s', got {link_bandwidth!r}"
            )
        req_q = raw_link.get("req_queue_size", DEFAULT_LINK_SETTINGS["req_queue_size"])
        if not _is_int(req_q) or req_q <= 0:
            raise ValueError(
                f"link {name!r}: req_queue_size must be a positive integer, got {req_q!r}"
            )
        resp_q = raw_link.get("resp_queue_size", DEFAULT_LINK_SETTINGS["resp_queue_size"])
        if not _is_int(resp_q) or resp_q <= 0:
            raise ValueError(
                f"link {name!r}: resp_queue_size must be a positive integer, got {resp_q!r}"
            )
        flow_control = raw_link.get("flow_control", DEFAULT_LINK_SETTINGS["flow_control"])
        if flow_control != "none":
            raise ValueError(
                f"link {name!r}: unsupported flow_control {flow_control!r} "
                "(only 'none' is implemented)"
            )

        entry = {
            "name": name,
            "src": src,
            "dst": dst,
            "link_delay": link_delay.strip(),
            "link_bandwidth": link_bandwidth.strip(),
            "req_queue_size": req_q,
            "resp_queue_size": resp_q,
            "flow_control": flow_control,
        }
        normalized_links.append(entry)
        out_edges[src].append(entry)

    # 1. Detect cycles across the directed graph first so cyclic specs always report "cycle".
    state = {cid: 0 for cid in chiplets}  # 0=unvisited, 1=visiting, 2=visited
    for start_node in chiplets:
        if state[start_node] != 0:
            continue
        stack = [(start_node, iter(out_edges[start_node]))]
        state[start_node] = 1
        while stack:
            node, edges_iter = stack[-1]
            try:
                edge = next(edges_iter)
                nxt = edge["dst"]
                if state[nxt] == 1:
                    raise ValueError(
                        f"chiplet links contain a cycle involving {node!r} -> {nxt!r}"
                    )
                if state[nxt] == 0:
                    state[nxt] = 1
                    stack.append((nxt, iter(out_edges[nxt])))
            except StopIteration:
                state[node] = 2
                stack.pop()

    # 2. Enforce out-degree <= 1 from non-memory chiplets and out-degree == 0 from memory_chiplet.
    for cid, edges in out_edges.items():
        if cid == memory_chiplet and edges:
            raise ValueError(
                f"memory_chiplet {memory_chiplet!r} cannot have outgoing links "
                f"(found out-degree {len(edges)})"
            )
        if len(edges) > 1:
            targets = ", ".join(e["dst"] for e in edges)
            raise ValueError(
                f"chiplet {cid!r} has out-degree {len(edges)} > 1 ({targets}); "
                "ambiguous routing toward memory_chiplet"
            )

    # 3. Verify every chiplet has a unique directed path terminating at memory_chiplet
    #    (prioritizing initiator-carrying chiplets in error reporting).
    ordered_check = sorted(
        chiplets.keys(), key=lambda c: (0 if c in initiator_chiplets else 1, c)
    )
    hop_counts = {}
    for cid in ordered_check:
        cur = cid
        hops = 0
        visited = {cur}
        while cur != memory_chiplet:
            edges = out_edges[cur]
            if not edges:
                prefix = (
                    f"disconnected initiator chiplet {cid!r}"
                    if cid in initiator_chiplets
                    else f"disconnected chiplet {cid!r}"
                )
                raise ValueError(
                    f"{prefix}: no directed path to memory_chiplet {memory_chiplet!r}"
                )
            cur = edges[0]["dst"]
            if cur in visited:
                raise ValueError(f"chiplet links contain a cycle reachable from {cid!r}")
            visited.add(cur)
            hops += 1
        hop_counts[cid] = hops

    return normalized_links, hop_counts


def normalize_system_spec(
    manifest,
    cache_line_size=None,
    mem_size_bytes=None,
    memory_type=None,
):
    """Validate and normalize a manifest containing ``system`` (or a ``config_a`` preset).

    Parameters
    ----------
    manifest : dict
        Full experiment manifest containing ``"system"`` (or ``configuration == "config_a"``),
        or a bare ``system`` spec dict containing ``"initiators"``.
    cache_line_size : int, optional
        Cache-line size in bytes (defaults to ``manifest["cache_line_size"]`` or ``64``).
    mem_size_bytes : int or str, optional
        Total addressable memory capacity in bytes (defaults to ``manifest["mem_size"]``
        or ``16 * 1024 * 1024``).
    memory_type : str, optional
        Memory target name, e.g. ``"simple"``, ``"ddr4"``, ``"hbm2"`` (defaults to
        ``manifest["memory"]`` or ``"simple"``).

    Returns
    -------
    dict
        Canonical, JSON-serializable, idempotent ``system`` specification dict.
    """
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")

    is_full_manifest = (
        "system" in manifest
        or "configuration" in manifest
        or "memory" in manifest
        or "workload" in manifest
        or "connection" in manifest
        or ("initiators" in manifest and "chiplets" not in manifest and "links" not in manifest
            and all(isinstance(v, dict) and "role" not in v and "kind" not in v
                    for v in manifest.get("initiators", {}).values())
            and set(manifest.get("initiators", {})).issubset(set(ROLES)))
    )

    experiment_block = manifest.get("experiment", {}) if is_full_manifest else {}
    if not isinstance(experiment_block, dict):
        raise ValueError("experiment must be a JSON object")

    if cache_line_size is None:
        cache_line_size = experiment_block.get(
            "cache_line_size", manifest.get("cache_line_size", 64)
        )
    if not _is_int(cache_line_size) or cache_line_size <= 0:
        raise ValueError(f"cache_line_size must be a positive integer, got {cache_line_size!r}")

    if mem_size_bytes is None:
        raw_mem_size = experiment_block.get(
            "mem_size", manifest.get("mem_size", DEFAULT_MEM_SIZE_BYTES)
        )
        mem_size_bytes = parse_memory_size_bytes(raw_mem_size)
    else:
        mem_size_bytes = parse_memory_size_bytes(mem_size_bytes)

    if memory_type is None:
        memory_type = experiment_block.get("memory", manifest.get("memory", "simple"))
    if not isinstance(memory_type, str) or not memory_type:
        raise ValueError(f"memory_type must be a non-empty string, got {memory_type!r}")

    if memory_type == "hbm2" and (
        mem_size_bytes < HBM2_PAIR_BYTES or mem_size_bytes % HBM2_PAIR_BYTES != 0
    ):
        raise ValueError("HBM2 requires a 128-byte-aligned memory size")

    default_num_blocks = experiment_block.get("num_blocks", manifest.get("num_blocks", 20))
    if not _is_int(default_num_blocks) or default_num_blocks <= 0:
        raise ValueError(f"num_blocks must be a positive integer, got {default_num_blocks!r}")

    default_workload = _normalize_workload_dict(
        manifest.get("workload") if is_full_manifest else None,
        "manifest",
    )

    if "system" in manifest:
        raw_system = manifest["system"]
    elif is_full_manifest:
        cfg_name = manifest.get("configuration", "config_a")
        if cfg_name == "custom":
            raise ValueError("configuration='custom' requires a 'system' object in manifest")
        raw_system = preset_to_system_spec(
            cfg_name,
            connection=manifest.get("connection", "xbar"),
            interconnect=manifest.get("interconnect"),
            workload=default_workload,
            initiators=manifest.get("initiators"),
            num_blocks=default_num_blocks,
        )
    else:
        raw_system = manifest

    if not isinstance(raw_system, dict):
        raise ValueError("system must be a JSON object")
    unknown_sys = set(raw_system) - ALLOWED_SYSTEM_KEYS
    if unknown_sys:
        raise ValueError(
            f"system contains unknown fields: {', '.join(sorted(unknown_sys))}"
        )

    chiplets = _normalize_chiplets(raw_system.get("chiplets"))

    if "memory_chiplet" in raw_system and raw_system["memory_chiplet"] is not None:
        memory_chiplet = raw_system["memory_chiplet"]
        if not isinstance(memory_chiplet, str) or memory_chiplet not in chiplets:
            raise ValueError(
                f"memory_chiplet {memory_chiplet!r} is not defined in system.chiplets"
            )
    elif len(chiplets) == 1:
        memory_chiplet = next(iter(chiplets))
    else:
        raise ValueError(
            "system.memory_chiplet is required when system.chiplets defines multiple chiplets"
        )

    raw_initiators = raw_system.get("initiators")
    if not isinstance(raw_initiators, dict) or not raw_initiators:
        raise ValueError("system.initiators must be a non-empty object")

    validated_initiators = {}
    adapters_by_id = {}
    initiator_chiplets = set()
    xbar_names = {f"xbar_{cid}" for cid in chiplets}

    for instance_id, raw_inst in raw_initiators.items():
        _require_identifier("initiator instance ID", instance_id)
        if instance_id in RESERVED_SYSTEM_ATTRS or instance_id in xbar_names:
            raise ValueError(
                f"initiator ID {instance_id!r} collides with reserved system attributes"
            )
        kind = _extract_component_kind(instance_id, raw_inst)
        adapter = get_initiator_adapter(kind)
        norm_inst = adapter.validate(
            raw_inst,
            instance_id=instance_id,
            default_workload=default_workload,
            default_num_blocks=default_num_blocks,
            cache_line_size=cache_line_size,
            memory_type=memory_type,
        )
        chiplet_ref = norm_inst.get("chiplet", "die0")
        if chiplet_ref not in chiplets:
            raise ValueError(
                f"initiator {instance_id!r} references unknown chiplet {chiplet_ref!r}"
            )
        initiator_chiplets.add(chiplet_ref)
        validated_initiators[instance_id] = norm_inst
        adapters_by_id[instance_id] = adapter

    links, _ = _validate_and_normalize_links(
        raw_system.get("links"),
        chiplets,
        memory_chiplet,
        initiator_chiplets,
    )
    link_names = {lnk["name"] for lnk in links}
    colliding_ids = set(validated_initiators) & link_names
    if colliding_ids:
        raise ValueError(
            f"initiator ID(s) collide with link name(s): {', '.join(sorted(colliding_ids))}"
        )

    # First pass: validate and reserve footprints for explicitly addressed instances.
    occupied = []
    final_initiators = {}

    def _record_and_check_footprint(instance_id, adapter, spec):
        raw_regions = list(
            adapter.address_footprint(
                spec,
                instance_id=instance_id,
                cache_line_size=cache_line_size,
                memory_type=memory_type,
            )
        )
        local_regions = []
        for entry in raw_regions:
            if len(entry) == 2:
                start, end = entry
                rlabel = "region"
            else:
                start, end, rlabel = entry
            if not _is_int(start) or not _is_int(end) or start < 0 or end < start:
                raise ValueError(
                    f"{instance_id}: invalid address range [{start!r}, {end!r}) for {rlabel}"
                )
            if start % cache_line_size != 0:
                raise ValueError(
                    f"{instance_id}: address base {hex(start)} ({rlabel}) is not "
                    f"{cache_line_size}-byte cache-line aligned"
                )
            if end > mem_size_bytes:
                raise ValueError(
                    f"{instance_id}: workload region [{hex(start)}, {hex(end)}) "
                    f"exceeds mem_size ({mem_size_bytes} bytes)"
                )
            for prev_start, prev_end, prev_label in local_regions:
                if start < prev_end and prev_start < end:
                    raise ValueError(
                        f"{instance_id}: intra-instance data regions overlap "
                        f"({rlabel} [{hex(start)}, {hex(end)}) vs "
                        f"{prev_label} [{hex(prev_start)}, {hex(prev_end)}))"
                    )
            for other_start, other_end, owner in occupied:
                if start < other_end and other_start < end:
                    raise ValueError(
                        f"{instance_id}: data region [{hex(start)}, {hex(end)}) "
                        f"overlaps {owner} [{hex(other_start)}, {hex(other_end)})"
                    )
            local_regions.append((start, end, rlabel))
        for start, end, _ in local_regions:
            occupied.append((start, end, instance_id))

    for instance_id, inst_spec in validated_initiators.items():
        if not inst_spec.get("auto_address", False):
            adapter = adapters_by_id[instance_id]
            clean_spec, _ = adapter.allocate_addresses(
                inst_spec,
                0,
                occupied,
                instance_id=instance_id,
                cache_line_size=cache_line_size,
                memory_type=memory_type,
            )
            clean_spec = {k: v for k, v in clean_spec.items() if not k.startswith("_")}
            _record_and_check_footprint(instance_id, adapter, clean_spec)
            final_initiators[instance_id] = clean_spec

    # Second pass: deterministically assign non-overlapping aligned addresses for auto_address instances.
    cursor = 0
    for instance_id, inst_spec in validated_initiators.items():
        if inst_spec.get("auto_address", False):
            adapter = adapters_by_id[instance_id]
            allocated_spec, cursor = adapter.allocate_addresses(
                inst_spec,
                cursor,
                occupied,
                instance_id=instance_id,
                cache_line_size=cache_line_size,
                memory_type=memory_type,
            )
            clean_spec = {k: v for k, v in allocated_spec.items() if not k.startswith("_")}
            _record_and_check_footprint(instance_id, adapter, clean_spec)
            final_initiators[instance_id] = clean_spec

    # Preserve original initiator declaration order in output dict.
    ordered_initiators = {
        instance_id: final_initiators[instance_id] for instance_id in validated_initiators
    }

    normalized_system = {
        "chiplets": chiplets,
        "memory_chiplet": memory_chiplet,
        "links": links,
        "initiators": ordered_initiators,
    }
    if "name" in raw_system and raw_system["name"] is not None:
        if not isinstance(raw_system["name"], str):
            raise ValueError("system.name must be a string")
        normalized_system["name"] = raw_system["name"]
    if "description" in raw_system and raw_system["description"] is not None:
        if not isinstance(raw_system["description"], str):
            raise ValueError("system.description must be a string")
        normalized_system["description"] = raw_system["description"]
    if raw_system.get("shared_caches") is not None:
        norm_sh = normalize_caches_config(
            {"shared": raw_system["shared_caches"]},
            ordered_initiators.keys(),
        )["shared"]
        for sh_id, sh_spec in norm_sh.items():
            member_chiplets = {ordered_initiators[m]["chiplet"] for m in sh_spec["initiators"]}
            if len(member_chiplets) != 1:
                raise ValueError(
                    f"system.shared_caches.{sh_id}: all connected initiators must reside on "
                    f"the same chiplet (got {sorted(member_chiplets)})"
                )
        normalized_system["shared_caches"] = norm_sh
    return normalized_system


def profiles_from_system_spec(normalized_spec):
    """Build ``{instance_id: WorkloadProfile}`` for synthetic/AI-kernel initiators in ``normalized_spec``."""
    profiles = {}
    for instance_id, inst_spec in normalized_spec["initiators"].items():
        role = inst_spec["role"]
        if role in ROLES and _WORKLOAD_PROFILE_FIELDS.issubset(inst_spec.keys()):
            profiles[instance_id] = _dict_to_profile(role, inst_spec)
    return profiles


def _active_chiplet_subgraph(normalized_spec):
    """Return active chiplets and links on paths from initiator chiplets or memory_chiplet."""
    out_link = {lnk["src"]: lnk for lnk in normalized_spec["links"]}
    mem_chiplet = normalized_spec["memory_chiplet"]
    active_chiplets = {mem_chiplet}
    active_links = set()
    hop_counts = {mem_chiplet: 0}

    for inst_spec in normalized_spec["initiators"].values():
        path = []
        cur = inst_spec["chiplet"]
        while cur != mem_chiplet:
            path.append(cur)
            lnk = out_link[cur]
            active_links.add(lnk["name"])
            cur = lnk["dst"]
        for dist, node in enumerate(reversed(path), start=1):
            active_chiplets.add(node)
            hop_counts[node] = dist
    return active_chiplets, active_links, hop_counts


def instantiate_custom_topology(
    system,
    normalized_spec,
    memory_target,
    cache_line_size=64,
    timeout="10ms",
    summary_dir=".",
    summary_arg="dsp_summary.json",
    memory_name="simple",
    memory_settings="",
    connection_name=None,
):
    """Instantiate coordinator, initiators, per-chiplet crossbars, and ChipletLinks on ``system``.

    Lazily imports ``m5.objects`` so pure-Python callers never depend on gem5.
    Returns ``(enabled_ids, topology_metadata)``.
    """
    from m5.objects import NoncoherentXBar, TrafficRunCoordinator

    initiators = normalized_spec["initiators"]
    chiplets = normalized_spec["chiplets"]
    links = normalized_spec["links"]
    memory_chiplet = normalized_spec["memory_chiplet"]

    active_chiplets, active_link_names, hop_counts = _active_chiplet_subgraph(normalized_spec)
    active_links = [lnk for lnk in links if lnk["name"] in active_link_names]

    if connection_name is None:
        connection_name = "chiplet_custom" if active_links else "xbar"

    expected_agents = sum(
        1
        for inst_spec in initiators.values()
        if get_initiator_adapter(inst_spec["role"]).participates_in_run_coordinator
    )
    coordinator = (
        TrafficRunCoordinator(expected_agents=expected_agents)
        if expected_agents > 0
        else None
    )
    if coordinator is not None:
        system.coordinator = coordinator

    xbars = {}
    for chiplet_id, xbar_cfg in chiplets.items():
        if chiplet_id not in active_chiplets:
            continue
        xbar = NoncoherentXBar(
            width=int(xbar_cfg["width"]),
            frontend_latency=int(xbar_cfg["frontend_latency"]),
            forward_latency=int(xbar_cfg["forward_latency"]),
            response_latency=int(xbar_cfg["response_latency"]),
        )
        setattr(system, f"xbar_{chiplet_id}", xbar)
        xbars[chiplet_id] = xbar

    enabled_ids = list(initiators.keys())
    per_chiplet_ports = {cid: {} for cid in xbars}
    shared_caches = normalized_spec.get("shared_caches") or {}
    shared_members = {
        m for sh in shared_caches.values() for m in sh["initiators"]
    }
    created_caches = []
    for instance_id, inst_spec in initiators.items():
        adapter = get_initiator_adapter(inst_spec["role"])
        chiplet_id = inst_spec["chiplet"]
        xbar_cfg = chiplets[chiplet_id]
        xbar_desc = (
            f"xbar_{chiplet_id}(width={xbar_cfg['width']}B, "
            f"fe={xbar_cfg['frontend_latency']}, "
            f"fwd={xbar_cfg['forward_latency']}, "
            f"resp={xbar_cfg['response_latency']})"
        )
        if instance_id == "dsp" and summary_arg:
            inst_summary = (
                summary_arg
                if os.path.isabs(summary_arg)
                else os.path.join(summary_dir, summary_arg)
            )
        else:
            inst_summary = os.path.join(summary_dir, f"{instance_id}_summary.json")

        sim_obj, req_ports = adapter.instantiate(
            system,
            instance_id,
            inst_spec,
            coordinator=coordinator,
            cache_line_size=cache_line_size,
            timeout=timeout,
            summary_dir=summary_dir,
            summary_path=inst_summary,
            memory_name=memory_name,
            connection_name=connection_name,
            memory_settings=memory_settings,
            crossbar_settings=xbar_desc,
        )
        if getattr(system, instance_id, None) is not sim_obj:
            setattr(system, instance_id, sim_obj)
        if not isinstance(req_ports, (list, tuple)):
            req_ports = (req_ports,)
        if inst_spec.get("cache") is not None:
            req_ports, cnames = attach_initiator_cache(
                system, instance_id, req_ports, inst_spec["cache"], cache_line_size,
                add_poc=(instance_id not in shared_members),
            )
            created_caches.extend(cnames)
        per_chiplet_ports[chiplet_id][instance_id] = tuple(req_ports)

    for chiplet_id, ports_map in per_chiplet_ports.items():
        if not ports_map:
            continue
        chiplet_shared = {
            cid: spec for cid, spec in shared_caches.items()
            if spec["initiators"][0] in ports_map
        }
        final_ports, sh_names = attach_shared_caches(
            system, ports_map, chiplet_shared, cache_line_size
        )
        created_caches.extend(sh_names)
        for port in final_ports:
            xbars[chiplet_id].cpu_side_ports = port

    if active_links:
        from m5.objects import ChipletLink

        for link_spec in active_links:
            link_name = link_spec["name"]
            link_obj = ChipletLink(
                link_delay=link_spec["link_delay"],
                link_bandwidth=link_spec["link_bandwidth"],
                req_queue_size=int(link_spec["req_queue_size"]),
                resp_queue_size=int(link_spec["resp_queue_size"]),
                flow_control=link_spec["flow_control"],
            )
            setattr(system, link_name, link_obj)
            xbars[link_spec["src"]].mem_side_ports = link_obj.cpu_side_port
            link_obj.mem_side_port = xbars[link_spec["dst"]].cpu_side_ports

    xbars[memory_chiplet].mem_side_ports = memory_target.upstream_port

    topology_metadata = {
        "name": normalized_spec.get(
            "name",
            "custom_multichiplet" if active_links else "custom_monolithic_xbar",
        ),
        "type": (
            "CustomMultiChipletInterconnect"
            if active_links
            else "CustomMonolithicXBarInterconnect"
        ),
        "memory_chiplet": memory_chiplet,
        "chiplets": {cid: dict(chiplets[cid]) for cid in xbars},
        "links": [dict(lnk) for lnk in active_links],
        "initiator_placement": {
            iid: initiators[iid]["chiplet"] for iid in enabled_ids
        },
        "initiator_hops_to_memory": {
            iid: hop_counts.get(initiators[iid]["chiplet"], 0) for iid in enabled_ids
        },
        "caches": created_caches,
    }
    return enabled_ids, topology_metadata
