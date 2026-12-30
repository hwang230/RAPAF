"""Modular, customizable cache hierarchy builder for RAPAF (pure Python).

Supports optional per-initiator private caches (unified L1/L2 or split L1I+L1D
for 2-port initiators), selective multi-initiator shared caches (e.g., shared
L2/LLC connecting a chosen subset of initiators), and configurable:
  - write_policy: 'write_back' (native gem5; 'write_through' explicitly rejected)
  - allocate_policy: 'write_allocate' | 'no_write_allocate' (gem5 WriteAllocator)
  - clusivity: 'mostly_incl' | 'mostly_excl' (+ writeback_clean)
  - replacement_policy: 'lru' | 'fifo' | 'random' | 'tree_plru' | 'brrip' | 'lfu'
  - structure: 'unified' | 'split'

Safe to import without gem5 ``m5`` modules; ``m5.objects`` is imported lazily
only inside instantiation functions. Empirical cache architecture benchmarks,
warm-vs-cold start studies, Qwen sizing, and Pareto-optimal operating points
are documented in ``docs/cache-studies.md`` (reproducible via
``tools/run_cache_study.py``).
"""

import os
import re

CACHE_STRUCTURES = ("unified", "split")
WRITE_POLICIES = ("write_back",)
UNSUPPORTED_WRITE_POLICIES = ("write_through",)
ALLOCATE_POLICIES = ("write_allocate", "no_write_allocate")
CLUSIVITIES = ("mostly_incl", "mostly_excl")
REPLACEMENT_POLICIES = {
    "lru": "LRURP",
    "fifo": "FIFORP",
    "random": "RandomRP",
    "tree_plru": "TreePLRURP",
    "brrip": "BRRIPRP",
    "lfu": "LFURP",
}

_SIZE_RE = re.compile(r"^\s*\d+\s*(?:[KMGT]?i?B)?\s*$")

_LEVEL_DEFAULTS = {
    "size": "64KiB",
    "assoc": 4,
    "tag_latency": 2,
    "data_latency": 2,
    "response_latency": 2,
    "mshrs": 16,
    "tgts_per_mshr": 20,
    "write_buffers": 8,
    "sequential_access": False,
    "write_policy": "write_back",
    "allocate_policy": "write_allocate",
    "clusivity": "mostly_incl",
    "replacement_policy": "lru",
    "coherent": True,
}

_ALLOWED_LEVEL_KEYS = frozenset(
    set(_LEVEL_DEFAULTS) | {"writeback_clean", "is_read_only"}
)
_ALLOWED_HIERARCHY_KEYS = frozenset({"structure", "l1", "l1i", "l1d", "l2"})
_ALLOWED_SHARED_KEYS = frozenset(set(_ALLOWED_LEVEL_KEYS) | {"initiators", "xbar_width"})
_ALLOWED_TOP_KEYS = frozenset({"initiators", "shared"})


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def normalize_cache_level_spec(raw, label="cache", *, default_read_only=False):
    """Validate and normalize a single cache level specification dict."""
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: cache level spec must be a JSON object")
    unknown = set(raw) - _ALLOWED_LEVEL_KEYS
    if unknown:
        raise ValueError(f"{label}: unknown cache fields: {', '.join(sorted(unknown))}")

    spec = dict(_LEVEL_DEFAULTS)
    spec.update(raw)

    size = spec["size"]
    if not isinstance(size, str) or not _SIZE_RE.match(size):
        raise ValueError(f"{label}: invalid cache size {size!r} (expected e.g. '64KiB', '512KiB')")
    spec["size"] = size.strip()

    for int_field in (
        "assoc", "tag_latency", "data_latency", "response_latency",
        "mshrs", "tgts_per_mshr", "write_buffers",
    ):
        val = spec[int_field]
        if not _is_int(val) or val <= 0:
            raise ValueError(f"{label}: {int_field} must be a positive integer, got {val!r}")

    if not isinstance(spec["sequential_access"], bool):
        raise ValueError(f"{label}: sequential_access must be a boolean")
    if not isinstance(spec["coherent"], bool):
        raise ValueError(f"{label}: coherent must be a boolean")

    wp = spec["write_policy"]
    if wp in UNSUPPORTED_WRITE_POLICIES:
        raise ValueError(
            f"{label}: write_policy={wp!r} is not natively supported by gem5 classic "
            "Cache/NoncoherentCache (write-back only); use 'write_back' or implement "
            "a dedicated write-through SimObject"
        )
    if wp not in WRITE_POLICIES:
        raise ValueError(
            f"{label}: unknown write_policy {wp!r} (supported: {', '.join(WRITE_POLICIES)})"
        )

    ap = spec["allocate_policy"]
    if ap not in ALLOCATE_POLICIES:
        raise ValueError(
            f"{label}: unknown allocate_policy {ap!r} (supported: {', '.join(ALLOCATE_POLICIES)})"
        )

    clusivity = spec["clusivity"]
    if clusivity not in CLUSIVITIES:
        raise ValueError(
            f"{label}: unknown clusivity {clusivity!r} (supported: {', '.join(CLUSIVITIES)})"
        )

    rp = spec["replacement_policy"]
    if not isinstance(rp, str) or rp.lower() not in REPLACEMENT_POLICIES:
        raise ValueError(
            f"{label}: unknown replacement_policy {rp!r} "
            f"(supported: {', '.join(sorted(REPLACEMENT_POLICIES))})"
        )
    spec["replacement_policy"] = rp.lower()

    if "writeback_clean" in raw:
        if not isinstance(raw["writeback_clean"], bool):
            raise ValueError(f"{label}: writeback_clean must be a boolean")
        spec["writeback_clean"] = raw["writeback_clean"]
    else:
        spec["writeback_clean"] = clusivity == "mostly_excl"

    if "is_read_only" in raw:
        if not isinstance(raw["is_read_only"], bool):
            raise ValueError(f"{label}: is_read_only must be a boolean")
        spec["is_read_only"] = raw["is_read_only"]
    else:
        spec["is_read_only"] = bool(default_read_only)

    return spec


def normalize_initiator_cache_spec(raw, label="initiator"):
    """Validate and normalize a per-initiator cache hierarchy (unified or split)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{label}: cache config must be a JSON object")
    unknown = set(raw) - _ALLOWED_HIERARCHY_KEYS
    if unknown:
        raise ValueError(f"{label}: unknown cache hierarchy fields: {', '.join(sorted(unknown))}")

    structure = raw.get("structure", "split" if ("l1i" in raw or "l1d" in raw) else "unified")
    if structure not in CACHE_STRUCTURES:
        raise ValueError(
            f"{label}: unknown cache structure {structure!r} (expected: {', '.join(CACHE_STRUCTURES)})"
        )

    normalized = {"structure": structure}
    if structure == "unified":
        if "l1i" in raw or "l1d" in raw:
            raise ValueError(f"{label}: l1i/l1d require structure='split'")
        if "l1" in raw and raw["l1"] is not None:
            normalized["l1"] = normalize_cache_level_spec(raw["l1"], f"{label}.l1")
    else:
        if "l1" in raw:
            raise ValueError(f"{label}: unified 'l1' cannot be combined with structure='split'")
        if "l1i" not in raw or "l1d" not in raw:
            raise ValueError(f"{label}: structure='split' requires both 'l1i' and 'l1d'")
        normalized["l1i"] = normalize_cache_level_spec(
            raw["l1i"], f"{label}.l1i", default_read_only=True
        )
        normalized["l1d"] = normalize_cache_level_spec(raw["l1d"], f"{label}.l1d")

    if "l2" in raw and raw["l2"] is not None:
        normalized["l2"] = normalize_cache_level_spec(raw["l2"], f"{label}.l2")

    if len(normalized) == 1:
        raise ValueError(f"{label}: cache hierarchy must specify at least one level (l1/l1i+l1d/l2)")
    return normalized


def build_caches_for_traffic_classes(initiators):
    """Auto-generate Pareto-optimal per-initiator cache specs from ``traffic_class`` tags.

    Uses ``TRAFFIC_CLASS_PROFILES`` in ``qos_contracts.py``:
      - ``latency_sensitive`` -> private 32 KiB FIFO L1 (2 ns tail-latency isolation)
      - ``control``           -> private 16 KiB LRU L1 (1 ns control isolation)
      - ``bandwidth_starving`` / ``compute_bound`` / ``best_effort`` -> uncached bypass
        (zero streaming tag overhead unless explicitly configured with an SLC)
    """
    from qos_contracts import TRAFFIC_CLASS_PROFILES

    if not isinstance(initiators, dict) or not initiators:
        raise ValueError("caches='auto' requires a non-empty initiators mapping")
    priv = {}
    matched_any = False
    for iid, cfg in initiators.items():
        if not isinstance(cfg, dict):
            continue
        tc = cfg.get("traffic_class")
        if not isinstance(tc, str) or not tc.strip():
            continue
        tc_clean = tc.strip()
        profile = TRAFFIC_CLASS_PROFILES.get(tc_clean)
        if profile is None:
            raise ValueError(
                f"initiator {iid!r}: unknown traffic_class {tc_clean!r} for caches='auto' "
                f"(registered: {', '.join(sorted(TRAFFIC_CLASS_PROFILES))})"
            )
        matched_any = True
        if profile.get("cache_profile") is not None:
            priv[iid] = dict(profile["cache_profile"])
    if not matched_any:
        raise ValueError(
            "caches='auto' requires at least one initiator with a 'traffic_class' field"
        )
    return normalize_caches_config({"initiators": priv, "shared": {}}, initiators.keys())


def normalize_caches_config(raw_caches, valid_initiators):
    """Validate and normalize top-level ``caches`` block (private + shared caches)."""
    if raw_caches is None:
        return None
    if not isinstance(raw_caches, dict):
        raise ValueError("caches must be a JSON object")
    unknown = set(raw_caches) - _ALLOWED_TOP_KEYS
    if unknown:
        raise ValueError(f"caches contains unknown fields: {', '.join(sorted(unknown))}")

    valid_set = set(valid_initiators)
    norm_inits = {}
    for iid, cfg in (raw_caches.get("initiators") or {}).items():
        if iid not in valid_set:
            raise ValueError(
                f"caches.initiators references unknown initiator {iid!r} "
                f"(available: {', '.join(sorted(valid_set))})"
            )
        if cfg is not None:
            norm_inits[iid] = normalize_initiator_cache_spec(cfg, f"caches.initiators.{iid}")

    norm_shared = {}
    assigned_shared = {}
    for cache_id, raw_sh in (raw_caches.get("shared") or {}).items():
        if not isinstance(cache_id, str) or not cache_id.isidentifier():
            raise ValueError(f"shared cache ID must be a valid identifier, got {cache_id!r}")
        if not isinstance(raw_sh, dict):
            raise ValueError(f"caches.shared.{cache_id} must be a JSON object")
        unknown_sh = set(raw_sh) - _ALLOWED_SHARED_KEYS
        if unknown_sh:
            raise ValueError(
                f"caches.shared.{cache_id}: unknown fields: {', '.join(sorted(unknown_sh))}"
            )
        members = raw_sh.get("initiators")
        if not isinstance(members, list) or not members:
            raise ValueError(f"caches.shared.{cache_id}: 'initiators' must be a non-empty list")
        for member in members:
            if member not in valid_set:
                raise ValueError(
                    f"caches.shared.{cache_id}: unknown initiator {member!r} "
                    f"(available: {', '.join(sorted(valid_set))})"
                )
            if member in assigned_shared:
                raise ValueError(
                    f"initiator {member!r} cannot connect to multiple shared caches "
                    f"({assigned_shared[member]!r} and {cache_id!r})"
                )
            assigned_shared[member] = cache_id
        xbar_width = raw_sh.get("xbar_width", 64)
        if not _is_int(xbar_width) or xbar_width <= 0:
            raise ValueError(f"caches.shared.{cache_id}: xbar_width must be positive")
        level_raw = {k: v for k, v in raw_sh.items() if k not in ("initiators", "xbar_width")}
        level_norm = normalize_cache_level_spec(level_raw, f"caches.shared.{cache_id}")
        norm_shared[cache_id] = {
            "initiators": list(members),
            "xbar_width": xbar_width,
            **level_norm,
        }

    return {"initiators": norm_inits, "shared": norm_shared}


def _instantiate_cache_simobject(spec, cache_line_size):
    """Instantiate a gem5 NoncoherentCache or Cache SimObject from a normalized level spec."""
    import m5.objects as mo

    cls = mo.Cache if spec["coherent"] else mo.NoncoherentCache
    rp_cls = getattr(mo, REPLACEMENT_POLICIES[spec["replacement_policy"]])

    kwargs = dict(
        size=spec["size"],
        assoc=spec["assoc"],
        tag_latency=spec["tag_latency"],
        data_latency=spec["data_latency"],
        response_latency=spec["response_latency"],
        mshrs=spec["mshrs"],
        tgts_per_mshr=spec["tgts_per_mshr"],
        write_buffers=spec["write_buffers"],
        sequential_access=spec["sequential_access"],
        clusivity=spec["clusivity"],
        writeback_clean=spec["writeback_clean"],
        is_read_only=spec["is_read_only"],
        replacement_policy=rp_cls(),
    )
    if spec["allocate_policy"] == "no_write_allocate":
        kwargs["write_allocator"] = mo.WriteAllocator(
            coalesce_limit=1,
            no_allocate_limit=1,
            delay_threshold=1,
            block_size=cache_line_size,
        )
    return cls(**kwargs)


def _attach_poc_bridge(system, name, upstream_port, width=64):
    """Attach a gem5 Point-of-Coherency CoherentXBar so downstream NoncoherentXBar/ChipletLink/MemCtrl only sees Read/Write."""
    import m5.objects as mo

    poc = mo.CoherentXBar(
        width=width,
        frontend_latency=0,
        forward_latency=0,
        response_latency=0,
        snoop_response_latency=0,
        point_of_coherency=True,
        point_of_unification=True,
    )
    setattr(system, name, poc)
    poc.cpu_side_ports = upstream_port
    return poc.mem_side_ports


def attach_initiator_cache(system, instance_id, req_ports, cache_spec, cache_line_size=64, *, add_poc=True):
    """Attach a normalized private cache hierarchy to ``req_ports``.

    Returns ``(downstream_ports, created_cache_attr_names)``.
    """
    if cache_spec is None:
        return tuple(req_ports), []

    import m5.objects as mo

    ports = tuple(req_ports)
    created = []
    any_coherent = False

    if cache_spec["structure"] == "split":
        if len(ports) < 2:
            raise ValueError(
                f"initiator {instance_id!r}: structure='split' requires at least 2 request ports "
                f"(e.g. CPU icache_port + dcache_port), got {len(ports)}"
            )
        l1i_name = f"{instance_id}_l1i"
        l1d_name = f"{instance_id}_l1d"
        l1i = _instantiate_cache_simobject(cache_spec["l1i"], cache_line_size)
        l1d = _instantiate_cache_simobject(cache_spec["l1d"], cache_line_size)
        setattr(system, l1i_name, l1i)
        setattr(system, l1d_name, l1d)
        created.extend([l1i_name, l1d_name])
        l1i.cpu_side = ports[0]
        l1d.cpu_side = ports[1]

        use_coherent = cache_spec["l1i"]["coherent"] or cache_spec["l1d"]["coherent"]
        any_coherent = any_coherent or use_coherent
        bus_name = f"{instance_id}_l1_xbar"
        bus = mo.L2XBar() if use_coherent else mo.NoncoherentXBar(
            width=cache_line_size, frontend_latency=1, forward_latency=1, response_latency=1
        )
        setattr(system, bus_name, bus)
        l1i.mem_side = bus.cpu_side_ports
        l1d.mem_side = bus.cpu_side_ports
        downstream = bus.mem_side_ports
    else:
        if len(ports) != 1:
            raise ValueError(
                f"initiator {instance_id!r}: structure='unified' expects 1 request port, got {len(ports)}"
            )
        downstream = ports[0]
        if "l1" in cache_spec:
            l1_name = f"{instance_id}_l1"
            l1 = _instantiate_cache_simobject(cache_spec["l1"], cache_line_size)
            setattr(system, l1_name, l1)
            created.append(l1_name)
            any_coherent = any_coherent or cache_spec["l1"]["coherent"]
            l1.cpu_side = downstream
            downstream = l1.mem_side

    if "l2" in cache_spec:
        if "l1" in cache_spec and cache_spec["l1"]["coherent"] and cache_spec["l2"]["coherent"]:
            l1_l2_bus = mo.L2XBar()
            setattr(system, f"{instance_id}_l1_l2_xbar", l1_l2_bus)
            l1_l2_bus.cpu_side_ports = downstream
            downstream = l1_l2_bus.mem_side_ports
        l2_name = f"{instance_id}_l2"
        l2 = _instantiate_cache_simobject(cache_spec["l2"], cache_line_size)
        setattr(system, l2_name, l2)
        created.append(l2_name)
        any_coherent = any_coherent or cache_spec["l2"]["coherent"]
        l2.cpu_side = downstream
        downstream = l2.mem_side

    if add_poc and any_coherent:
        downstream = _attach_poc_bridge(system, f"{instance_id}_poc", downstream, width=cache_line_size)

    return (downstream,), created


def attach_shared_caches(system, initiator_ports_map, shared_specs, cache_line_size=64):
    """Connect selected initiators through shared caches before the main interconnect.

    Parameters
    ----------
    initiator_ports_map : dict[str, tuple[Port]]
        Mapping of ``instance_id -> downstream request ports`` (after any private caches).
    shared_specs : dict[str, dict]
        Normalized ``caches["shared"]`` dict.

    Returns
    -------
    tuple[list[Port], list[str]]
        ``(ports_to_connect_to_interconnect, created_shared_cache_names)``.
    """
    if not shared_specs:
        all_ports = [p for ports in initiator_ports_map.values() for p in ports]
        return all_ports, []

    import m5.objects as mo

    grouped = set()
    final_ports = []
    created = []

    for cache_id, spec in shared_specs.items():
        bus_name = f"{cache_id}_xbar"
        bus = (
            mo.L2XBar(width=int(spec["xbar_width"]))
            if spec["coherent"]
            else mo.NoncoherentXBar(
                width=int(spec["xbar_width"]),
                frontend_latency=1,
                forward_latency=1,
                response_latency=1,
            )
        )
        setattr(system, bus_name, bus)
        for member in spec["initiators"]:
            grouped.add(member)
            for port in initiator_ports_map[member]:
                bus.cpu_side_ports = port

        cache_name = f"shared_{cache_id}"
        cache_obj = _instantiate_cache_simobject(spec, cache_line_size)
        setattr(system, cache_name, cache_obj)
        created.append(cache_name)
        cache_obj.cpu_side = bus.mem_side_ports
        out_port = cache_obj.mem_side
        if spec["coherent"]:
            out_port = _attach_poc_bridge(system, f"shared_{cache_id}_poc", out_port, width=int(spec["xbar_width"]))
        final_ports.append(out_port)

    for iid, ports in initiator_ports_map.items():
        if iid not in grouped:
            final_ports.extend(ports)

    return final_ports, created


def collect_cache_metrics(stats_path, cache_names):
    """Extract native gem5 cache statistics for each instantiated cache."""
    if not cache_names or not stats_path or not os.path.exists(stats_path):
        return {}

    raw_stats = {}
    with open(stats_path, encoding="utf-8", errors="replace") as stream:
        text = stream.read()
    blocks = text.split("---------- Begin Simulation Statistics ----------")
    section = blocks[-1] if blocks else text
    for line in section.splitlines():
        fields = line.split()
        if len(fields) < 2 or fields[0].startswith("#"):
            continue
        try:
            raw_stats[fields[0]] = float(fields[1])
        except ValueError:
            continue

    stat_map = {
        "overall_hits": "overallHits::total",
        "overall_misses": "overallMisses::total",
        "overall_accesses": "overallAccesses::total",
        "overall_miss_rate": "overallMissRate::total",
        "overall_avg_miss_latency_ticks": "overallAvgMissLatency::total",
        "writebacks": "writebacks::total",
        "replacements": "replacements",
    }

    report = {}
    for cname in cache_names:
        prefix = f"system.{cname}."
        entry = {}
        for out_key, leaf in stat_map.items():
            full_key = prefix + leaf
            if full_key in raw_stats:
                val = raw_stats[full_key]
                entry[out_key] = int(val) if out_key in (
                    "overall_hits", "overall_misses", "overall_accesses",
                    "writebacks", "replacements",
                ) and val.is_integer() else val
            else:
                entry[out_key] = None
        report[cname] = entry
    return report
