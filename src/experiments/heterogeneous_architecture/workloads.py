"""Workload definitions and role-specific traffic profiles.

Workload identity is independent from the hardware initiator that drives it.
Configuration A runs DSP, NPU, and MCU traffic together. AI kernels select an
NPU traffic profile while DSP and MCU retain their transfer/signal and control
traffic profiles.
"""

from dataclasses import dataclass
import math
import re


ROLES = ("dsp", "npu", "mcu")
KERNELS = ("convolution", "attention", "gemm", "rnn")
WORKLOADS = ("synthetic", "ai_kernel")
CONFIGURATIONS = ("config_a", "custom")
PRESET_SIZES = ("small", "medium", "large")
ADAPT_MODES = ("none", "aimd", "hysteresis")
ADAPT_SIGNALS = (
    "retry_rate",
    "latency_ratio",
    "peer_latency",
    "link_occupancy",
    "combined",
)
_LATENCY_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*(?:ps|ns|us|ms|s)$")
_ADAPTIVE_SUBKEY_ALIASES = {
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


@dataclass(frozen=True)
class WorkloadProfile:
    initiator: str
    read_streams: tuple
    write_streams: tuple
    input_base: int
    aux_base: int
    state_base: int
    output_base: int
    region_size: int
    request_size: int
    stride: int
    burst_count: int
    request_spacing: str
    max_outstanding: int
    compute_delay: str
    idle_gap: str
    payload_seed: int
    traffic_style: str
    dimension0: int
    dimension1: int
    dimension2: int
    kernel_size: int
    heads: int
    tile_size: int
    input_reads_per_block: int = 0
    aux_reads_per_block: int = 0
    state_reads_per_block: int = 0
    work_blocks: int = 0
    output_channels: int = 0
    traffic_formula: str = ""
    traffic_model: dict = None
    verification: str = "final"
    read_burst_count: int = 0
    write_burst_count: int = 0
    start_offset: str = "0ns"
    traffic_class: str = "best_effort"
    latency_sensitive: bool = False
    adapt_mode: str = "none"
    adapt_signal: str = "combined"
    min_outstanding: int = 1
    adapt_interval: str = "1us"
    adapt_high_threshold: float = 0.25
    adapt_low_threshold: float = 0.05
    adapt_step_up: int = 1
    adapt_step_down: int = 2
    adapt_decrease_factor: float = 0.5

    @property
    def reads_per_block(self):
        stream_reads = (self.input_reads_per_block + self.aux_reads_per_block
                        + self.state_reads_per_block)
        if stream_reads:
            return stream_reads
        return self.read_burst_count or self.burst_count

    @property
    def writes_per_block(self):
        return self.write_burst_count or self.burst_count


def normalize_adaptive_overrides(overrides):
    """Flatten optional nested `adaptive` dict into canonical initiator keys."""
    if not overrides:
        return {}
    normalized = dict(overrides)
    if "adaptive" not in normalized:
        return normalized
    adaptive = normalized.pop("adaptive")
    if adaptive is None:
        return normalized
    if not isinstance(adaptive, dict):
        raise ValueError("adaptive configuration must be a JSON object")

    seen_in_adaptive = {}
    for raw_key, value in adaptive.items():
        canonical = _ADAPTIVE_SUBKEY_ALIASES.get(raw_key)
        if canonical is None:
            raise ValueError(f"unknown adaptive parameter: {raw_key!r}")
        if canonical in seen_in_adaptive:
            prev_key, prev_val = seen_in_adaptive[canonical]
            if prev_val != value:
                raise ValueError(
                    f"conflicting adaptive overrides for {canonical}: "
                    f"{prev_key}={prev_val!r} vs {raw_key}={value!r}"
                )
        seen_in_adaptive[canonical] = (raw_key, value)
        if canonical in normalized and normalized[canonical] != value:
            raise ValueError(
                f"conflicting initiator and adaptive overrides for {canonical}: "
                f"{normalized[canonical]!r} vs {value!r}"
            )
        normalized[canonical] = value
    return normalized


def _parse_latency_magnitude(name, value, *, require_positive=False):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a latency string like '1us', got {value!r}")
    match = _LATENCY_RE.match(value.strip())
    if not match:
        raise ValueError(f"{name} must be a valid latency string, got {value!r}")
    magnitude = float(match.group(1))
    if require_positive and magnitude <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return magnitude


def _require_finite_float(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _validate_adaptive_values(role, values):
    _parse_latency_magnitude(f"{role}.start_offset", values["start_offset"])
    traffic_class = values["traffic_class"]
    if not isinstance(traffic_class, str) or not traffic_class.strip():
        raise ValueError(f"{role}.traffic_class must be a non-empty string")
    if not isinstance(values["latency_sensitive"], bool):
        raise ValueError(f"{role}.latency_sensitive must be a boolean")

    adapt_mode = values["adapt_mode"]
    if not isinstance(adapt_mode, str) or adapt_mode not in ADAPT_MODES:
        raise ValueError(
            f"{role}.adapt_mode must be one of {ADAPT_MODES}, got {adapt_mode!r}"
        )
    adapt_signal = values["adapt_signal"]
    if not isinstance(adapt_signal, str) or adapt_signal not in ADAPT_SIGNALS:
        raise ValueError(
            f"{role}.adapt_signal must be one of {ADAPT_SIGNALS}, got {adapt_signal!r}"
        )

    max_ot = _require_positive_int(f"{role}.max_outstanding", values["max_outstanding"])
    min_ot = _require_positive_int(f"{role}.min_outstanding", values["min_outstanding"])
    if min_ot < 1 or min_ot > max_ot:
        raise ValueError(
            f"{role}.min_outstanding ({min_ot}) must be in [1, max_outstanding ({max_ot})]"
        )

    _parse_latency_magnitude(
        f"{role}.adapt_interval",
        values["adapt_interval"],
        require_positive=(adapt_mode != "none"),
    )
    high = _require_finite_float(
        f"{role}.adapt_high_threshold", values["adapt_high_threshold"]
    )
    low = _require_finite_float(
        f"{role}.adapt_low_threshold", values["adapt_low_threshold"]
    )
    factor = _require_finite_float(
        f"{role}.adapt_decrease_factor", values["adapt_decrease_factor"]
    )
    _require_positive_int(f"{role}.adapt_step_up", values["adapt_step_up"])
    _require_positive_int(f"{role}.adapt_step_down", values["adapt_step_down"])

    if low < 0.0 or high < low:
        raise ValueError(
            f"{role} adaptive thresholds must satisfy 0 <= low_threshold ({low}) "
            f"<= high_threshold ({high})"
        )
    if not (0.0 < factor < 1.0):
        raise ValueError(
            f"{role}.adapt_decrease_factor must be strictly between 0 and 1, got {factor!r}"
        )

    values["adapt_high_threshold"] = high
    values["adapt_low_threshold"] = low
    values["adapt_decrease_factor"] = factor


def _profile(role, defaults, overrides):
    values = dict(defaults)
    values.update(normalize_adaptive_overrides(overrides))
    profile = WorkloadProfile(initiator=role, **values)
    checked = dict(profile.__dict__)
    _validate_adaptive_values(role, checked)
    if (
        checked["adapt_high_threshold"] != profile.adapt_high_threshold
        or checked["adapt_low_threshold"] != profile.adapt_low_threshold
        or checked["adapt_decrease_factor"] != profile.adapt_decrease_factor
    ):
        checked.pop("initiator", None)
        return WorkloadProfile(initiator=role, **checked)
    return profile


ROLE_DEFAULTS = {
    "dsp": dict(read_streams=("sequential_input",),
                write_streams=("sequential_output",), input_base=0x1000,
                aux_base=0x100000, state_base=0x200000,
                output_base=0x8000, region_size=0x1000, request_size=64,
                stride=64, burst_count=8, request_spacing="1ns",
                max_outstanding=1, compute_delay="100ns", idle_gap="1us",
                payload_seed=0xD5, traffic_style="dsp_block",
                dimension0=128, dimension1=128, dimension2=64,
                kernel_size=3, heads=1, tile_size=16),
    "npu": dict(read_streams=("input_tile", "weight_tile"),
                write_streams=("output_tile",), input_base=0x40000,
                aux_base=0x50000, state_base=0x60000,
                output_base=0x60000, region_size=0x4000, request_size=64,
                stride=64, burst_count=16, request_spacing="2ns",
                max_outstanding=8, compute_delay="0ns", idle_gap="0ns",
                payload_seed=0x4E, traffic_style="npu_stream",
                dimension0=128, dimension1=128, dimension2=64,
                kernel_size=3, heads=1, tile_size=16),
    "mcu": dict(read_streams=("control",),
                write_streams=("descriptor",), input_base=0x70000,
                aux_base=0x71000, state_base=0x72000,
                output_base=0x78000, region_size=0x1000, request_size=32,
                stride=32, burst_count=1, request_spacing="250ns",
                max_outstanding=1, compute_delay="0ns", idle_gap="2us",
                payload_seed=0x4D, traffic_style="mcu_control",
                dimension0=128, dimension1=128, dimension2=64,
                kernel_size=1, heads=1, tile_size=16),
}


ELEMENT_BYTES = 2  # FP16 traffic model
REQUEST_BYTES = 64
NPU_PEAK_FLOPS = 1_000_000_000_000  # common 1-TFLOP/s timing assumption
DEFAULT_AI_BASE = 0x100000  # 1 MiB offset, strictly above DSP/MCU regions
DEFAULT_STREAM_ALIGN = 0x1000  # 4 KiB page alignment between tensor streams


# Named size presets for Convolution and GEMM.
# - "small": exact Progress Report 3 baseline configurations.
# - "medium": sustained mid-scale workloads with max_outstanding=16 (Little's Law
#   concurrency target for saturating 16 GB/s crossbar / DDR4).
# - "large": sustained ResNet-18 conv2_x / macro-tiled GEMM workloads with
#   max_outstanding=32 that fit within the default 16 MiB address space while
#   pushing crossbar, chiplet, DDR4, and HBM2 memory bandwidth.
CONVOLUTION_PRESETS = {
    "small": dict(
        height=31,
        width=32,
        cin=24,
        cout=32,
        kernel=3,
        tile=16,
        max_outstanding=8,
        request_spacing="1ns",
    ),
    "medium": dict(
        height=32,
        width=32,
        cin=64,
        cout=64,
        kernel=3,
        tile=16,
        max_outstanding=16,
        request_spacing="1ns",
    ),
    "large": dict(
        height=56,
        width=56,
        cin=64,
        cout=64,
        kernel=3,
        tile=16,
        max_outstanding=32,
        request_spacing="1ns",
    ),
}

GEMM_PRESETS = {
    "small": dict(
        m=128,
        n=128,
        k=120,
        tile=16,
        max_outstanding=8,
        request_spacing="1ns",
    ),
    "medium": dict(
        m=256,
        n=256,
        k=256,
        tile=16,
        max_outstanding=16,
        request_spacing="1ns",
    ),
    "large": dict(
        m=512,
        n=512,
        k=256,
        tile=32,
        max_outstanding=32,
        request_spacing="1ns",
    ),
}


def _ceil_div(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def _align_up(value, alignment):
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return _ceil_div(value, alignment) * alignment


def _require_positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _requests_for(elements, element_bytes=ELEMENT_BYTES, request_size=REQUEST_BYTES):
    return _ceil_div(elements * element_bytes, request_size)


def _compute_delay_ns(flops, peak_flops=NPU_PEAK_FLOPS):
    return max(1, _ceil_div(flops * 1_000_000_000, peak_flops))


def compute_stream_layout(
    input_reads,
    aux_reads,
    writes,
    work_blocks,
    *,
    request_size=REQUEST_BYTES,
    stride=REQUEST_BYTES,
    base_addr=DEFAULT_AI_BASE,
    cache_line_size=REQUEST_BYTES,
    stream_align=DEFAULT_STREAM_ALIGN,
    state_reads=0,
):
    """Compute cache-line aligned, non-overlapping per-stream bases and region_size.

    In SyntheticInitiatorBase, AI-kernel addresses for stream s, block b, and
    request index i follow:
        addr = base_s + b * region_size + i * stride

    Choosing region_size >= max_stream_span guarantees that consecutive blocks
    within every stream never overlap, while sequentially aligning each active
    stream base guarantees zero inter-stream overlap regardless of workload scale.
    """
    _require_positive_int("input_reads", input_reads)
    _require_positive_int("aux_reads", aux_reads)
    _require_positive_int("writes", writes)
    _require_positive_int("work_blocks", work_blocks)
    _require_positive_int("request_size", request_size)
    _require_positive_int("stride", stride)
    _require_positive_int("cache_line_size", cache_line_size)
    _require_positive_int("stream_align", stream_align)
    if isinstance(state_reads, bool) or not isinstance(state_reads, int) or state_reads < 0:
        raise ValueError(f"state_reads must be a non-negative integer, got {state_reads!r}")
    if isinstance(base_addr, bool) or not isinstance(base_addr, int) or base_addr < 0:
        raise ValueError(f"base_addr must be a non-negative integer, got {base_addr!r}")
    if request_size > cache_line_size or cache_line_size % request_size != 0:
        raise ValueError("request_size must be a positive divisor of cache_line_size")
    if stride < request_size:
        raise ValueError("stride must be at least request_size")
    if stream_align % cache_line_size != 0:
        raise ValueError("stream_align must be a multiple of cache_line_size")
    if base_addr % cache_line_size != 0:
        raise ValueError("base_addr must be cache-line aligned")

    active_counts = [input_reads, aux_reads, writes]
    if state_reads > 0:
        active_counts.append(state_reads)
    max_requests = max(active_counts)
    min_block_span = (max_requests - 1) * stride + request_size
    region_size = _align_up(min_block_span, cache_line_size)

    def _stream_extent(req_count):
        return (work_blocks - 1) * region_size + (req_count - 1) * stride + request_size

    input_base = _align_up(base_addr, stream_align)
    input_end = input_base + _stream_extent(input_reads)

    aux_base = _align_up(input_end, stream_align)
    aux_end = aux_base + _stream_extent(aux_reads)

    cursor = aux_end
    if state_reads > 0:
        state_base = _align_up(cursor, stream_align)
        state_end = state_base + _stream_extent(state_reads)
        cursor = state_end
    else:
        state_base = None
        state_end = None

    output_base = _align_up(cursor, stream_align)
    output_end = output_base + _stream_extent(writes)

    if state_base is None:
        # Unused 3rd stream for 2-stream kernels (convolution, gemm); keep it
        # cache-line aligned without consuming additional address space.
        state_base = output_base

    return dict(
        input_base=input_base,
        aux_base=aux_base,
        state_base=state_base,
        output_base=output_base,
        region_size=region_size,
        input_end=input_end,
        aux_end=aux_end,
        state_end=state_end,
        output_end=output_end,
        required_memory_bytes=output_end,
    )


def _convolution_profile_dict(
    height=31,
    width=32,
    cin=24,
    cout=32,
    kernel=3,
    tile=16,
    *,
    preset=None,
    tile_cout=None,
    conv_stride=1,
    element_bytes=ELEMENT_BYTES,
    request_size=REQUEST_BYTES,
    stride=None,
    request_spacing="1ns",
    max_outstanding=8,
    idle_gap="0ns",
    payload_seed=0xC0,
    peak_flops=NPU_PEAK_FLOPS,
    base_addr=DEFAULT_AI_BASE,
    cache_line_size=REQUEST_BYTES,
    stream_align=DEFAULT_STREAM_ALIGN,
):
    _require_positive_int("height", height)
    _require_positive_int("width", width)
    _require_positive_int("cin", cin)
    _require_positive_int("cout", cout)
    _require_positive_int("kernel", kernel)
    _require_positive_int("tile", tile)
    _require_positive_int("conv_stride", conv_stride)
    _require_positive_int("element_bytes", element_bytes)
    _require_positive_int("request_size", request_size)
    _require_positive_int("max_outstanding", max_outstanding)
    _require_positive_int("peak_flops", peak_flops)

    tile_cout = tile if tile_cout is None else _require_positive_int("tile_cout", tile_cout)
    stride = request_size if stride is None else _require_positive_int("stride", stride)

    # 1. Packet counts per tile: how many 64-byte read/write requests one tile sends.
    output_height = _ceil_div(height, conv_stride)
    output_width = _ceil_div(width, conv_stride)
    patch_span = (tile - 1) * conv_stride + kernel
    input_elements = patch_span * patch_span * cin
    weight_elements = kernel * kernel * cin * tile_cout
    output_elements = tile * tile * tile_cout

    input_reads = _requests_for(input_elements, element_bytes, request_size)
    weight_reads = _requests_for(weight_elements, element_bytes, request_size)
    writes = _requests_for(output_elements, element_bytes, request_size)

    # 2. Tile count: how many tiles (work_blocks) the NPU repeats to finish the layer.
    output_tiles = (
        _ceil_div(output_height, tile)
        * _ceil_div(output_width, tile)
        * _ceil_div(cout, tile_cout)
    )

    # 3. Simulated compute pause: how long the NPU waits between reading and writing.
    # 2 -> 1 multiply + 1 add
    # tile*tile*tile_cout -> number of output pixels to compute PER TILE
    # 2*kernel*kernel*cin -> number of ops per output pixel
    flops = 2 * tile * tile * tile_cout * kernel * kernel * cin
    compute_delay_ns = _compute_delay_ns(flops, peak_flops)

    # 4. Memory addresses: non-overlapping input, weight, and output zones in RAM.
    layout = compute_stream_layout(
        input_reads=input_reads,
        aux_reads=weight_reads,
        writes=writes,
        work_blocks=output_tiles,
        request_size=request_size,
        stride=stride,
        base_addr=base_addr,
        cache_line_size=cache_line_size,
        stream_align=stream_align,
    )

    # reads and writes are per tile, not total
    tile_payload_bytes = (input_reads + weight_reads + writes) * request_size
    total_work_reads = output_tiles * (input_reads + weight_reads)
    total_work_writes = output_tiles * writes
    total_payload_bytes = (total_work_reads + total_work_writes) * request_size

    traffic_model = {
        "element_bytes": element_bytes,
        "input_shape": [height, width, cin],
        "weight_shape": [kernel, kernel, cin, cout],
        "output_shape": [output_height, output_width, cout],
        "conv_stride": conv_stride,
        "nominal_input_bytes": (
            height * width * cin + kernel * kernel * cin * cout
        ) * element_bytes,
        "tile_shape": [tile, tile, tile_cout],
        "input_patch_elements": input_elements,
        "weight_tile_elements": weight_elements,
        "output_tile_elements": output_elements,
        "input_patch_requests": input_reads,
        "weight_tile_requests": weight_reads,
        "output_tile_requests": writes,
        "npu_blocks": output_tiles,
        "total_work_reads": total_work_reads,
        "total_work_writes": total_work_writes,
        "total_payload_bytes": total_payload_bytes,
        "flops_per_tile": flops,
        "total_flops": flops * output_tiles,
        "operational_intensity_flops_per_byte": flops / tile_payload_bytes,
        "peak_flops_per_second": peak_flops,
        "required_memory_bytes": layout["required_memory_bytes"],
        "cross_tile_reuse": "none; each block reloads its input patch and weight tile",
    }
    if preset is not None:
        traffic_model["preset"] = preset

    return dict(
        read_streams=("input_patch", "weight_tile"),
        write_streams=("output_tile",),
        input_base=layout["input_base"],
        aux_base=layout["aux_base"],
        state_base=layout["state_base"],
        output_base=layout["output_base"],
        region_size=layout["region_size"],
        request_size=request_size,
        stride=stride,
        burst_count=input_reads + weight_reads,
        read_burst_count=input_reads + weight_reads,
        write_burst_count=writes,
        # 5. Injection aggressiveness: pacing and max in-flight requests on the interconnect.
        request_spacing=request_spacing,
        max_outstanding=max_outstanding,
        compute_delay=f"{compute_delay_ns}ns",
        idle_gap=idle_gap,
        payload_seed=payload_seed,
        traffic_style="convolution",
        dimension0=height,
        dimension1=width,
        dimension2=cin,
        kernel_size=kernel,
        heads=1,
        tile_size=tile,
        input_reads_per_block=input_reads,
        aux_reads_per_block=weight_reads,
        work_blocks=output_tiles,
        output_channels=cout,
        traffic_formula=(
            "FP16 SAME convolution: input patch (((T-1)*S+R)^2*Cin), "
            "weights (R^2*Cin*Tcout), output (T^2*Tcout); each tensor bytes "
            "rounded up to request_size packets. One NPU block is one "
            "spatial/output-channel tile."
        ),
        traffic_model=traffic_model,
    )


def _gemm_profile_dict(
    m=128,
    n=128,
    k=120,
    tile=16,
    *,
    preset=None,
    tile_m=None,
    tile_n=None,
    element_bytes=ELEMENT_BYTES,
    request_size=REQUEST_BYTES,
    stride=None,
    request_spacing="1ns",
    max_outstanding=8,
    idle_gap="0ns",
    payload_seed=0x6D,
    peak_flops=NPU_PEAK_FLOPS,
    base_addr=DEFAULT_AI_BASE,
    cache_line_size=REQUEST_BYTES,
    stream_align=DEFAULT_STREAM_ALIGN,
):
    _require_positive_int("m", m)
    _require_positive_int("n", n)
    _require_positive_int("k", k)
    _require_positive_int("tile", tile)
    _require_positive_int("element_bytes", element_bytes)
    _require_positive_int("request_size", request_size)
    _require_positive_int("max_outstanding", max_outstanding)
    _require_positive_int("peak_flops", peak_flops)

    tile_m = tile if tile_m is None else _require_positive_int("tile_m", tile_m)
    tile_n = tile if tile_n is None else _require_positive_int("tile_n", tile_n)
    stride = request_size if stride is None else _require_positive_int("stride", stride)

    # 1. Packet counts per tile: how many 64-byte read/write requests one tile sends.
    a_elements = tile_m * k
    b_elements = k * tile_n
    c_elements = tile_m * tile_n

    a_reads = _requests_for(a_elements, element_bytes, request_size)
    b_reads = _requests_for(b_elements, element_bytes, request_size)
    writes = _requests_for(c_elements, element_bytes, request_size)

    # 2. Tile count: how many tiles (work_blocks) the NPU repeats to finish C[M, N].
    output_tiles = _ceil_div(m, tile_m) * _ceil_div(n, tile_n)

    # 3. Simulated compute pause: how long the NPU waits between reading and writing.
    # tile_m*tile_n -> num of output pixels
    # 2*k -> flops per output pixel
    flops = 2 * tile_m * tile_n * k
    compute_delay_ns = _compute_delay_ns(flops, peak_flops)

    # 4. Memory addresses: non-overlapping A, B, and C zones in RAM.
    layout = compute_stream_layout(
        input_reads=a_reads,
        aux_reads=b_reads,
        writes=writes,
        work_blocks=output_tiles,
        request_size=request_size,
        stride=stride,
        base_addr=base_addr,
        cache_line_size=cache_line_size,
        stream_align=stream_align,
    )

    # reads and writes PER TILE
    tile_payload_bytes = (a_reads + b_reads + writes) * request_size
    total_work_reads = output_tiles * (a_reads + b_reads)
    total_work_writes = output_tiles * writes
    total_payload_bytes = (total_work_reads + total_work_writes) * request_size

    traffic_model = {
        "element_bytes": element_bytes,
        "A_shape": [m, k],
        "B_shape": [k, n],
        "C_shape": [m, n],
        "tile_shape": [tile_m, tile_n, tile],
        "nominal_input_bytes": (m * k + k * n) * element_bytes,
        "A_tile_elements": a_elements,
        "B_tile_elements": b_elements,
        "C_tile_elements": c_elements,
        "A_tile_requests": a_reads,
        "B_tile_requests": b_reads,
        "C_tile_requests": writes,
        "npu_blocks": output_tiles,
        "total_work_reads": total_work_reads,
        "total_work_writes": total_work_writes,
        "total_payload_bytes": total_payload_bytes,
        "flops_per_tile": flops,
        "total_flops": flops * output_tiles,
        "operational_intensity_flops_per_byte": flops / tile_payload_bytes,
        "peak_flops_per_second": peak_flops,
        "required_memory_bytes": layout["required_memory_bytes"],
        "cross_tile_reuse": "none; each output tile reloads A and B tiles",
    }
    if preset is not None:
        traffic_model["preset"] = preset

    return dict(
        read_streams=("A_tile", "B_tile"),
        write_streams=("C_tile",),
        input_base=layout["input_base"],
        aux_base=layout["aux_base"],
        state_base=layout["state_base"],
        output_base=layout["output_base"],
        region_size=layout["region_size"],
        request_size=request_size,
        stride=stride,
        burst_count=a_reads + b_reads,
        read_burst_count=a_reads + b_reads,
        write_burst_count=writes,
        # 5. Injection aggressiveness: pacing and max in-flight requests on the interconnect.
        request_spacing=request_spacing,
        max_outstanding=max_outstanding,
        compute_delay=f"{compute_delay_ns}ns",
        idle_gap=idle_gap,
        payload_seed=payload_seed,
        traffic_style="gemm",
        dimension0=m,
        dimension1=n,
        dimension2=k,
        kernel_size=1,
        heads=1,
        tile_size=tile,
        input_reads_per_block=a_reads,
        aux_reads_per_block=b_reads,
        work_blocks=output_tiles,
        traffic_formula=(
            "FP16 GEMM C[M,N]=A[M,K]B[K,N]: per output tile read "
            "A[Tm,K] and B[K,Tn], then write C[Tm,Tn]; A/B are reloaded for "
            "each output tile (no cross-tile cache reuse)."
        ),
        traffic_model=traffic_model,
    )


def _resolve_preset(kernel_name, presets, preset):
    if preset is None:
        return {}
    if preset not in presets:
        valid = ", ".join(PRESET_SIZES)
        raise ValueError(
            f"unknown {kernel_name} preset: {preset!r} (expected one of: {valid})"
        )
    return dict(presets[preset])


def build_convolution_profile(
    height=None,
    width=None,
    cin=None,
    cout=None,
    kernel=None,
    tile=None,
    *,
    preset=None,
    tile_cout=None,
    conv_stride=1,
    element_bytes=ELEMENT_BYTES,
    request_size=REQUEST_BYTES,
    stride=None,
    request_spacing=None,
    max_outstanding=None,
    idle_gap="0ns",
    payload_seed=0xC0,
    peak_flops=NPU_PEAK_FLOPS,
    base_addr=DEFAULT_AI_BASE,
    cache_line_size=REQUEST_BYTES,
    stream_align=DEFAULT_STREAM_ALIGN,
    **overrides,
):
    """Build a dynamically parameterized FP16 2D convolution WorkloadProfile."""
    overrides = normalize_adaptive_overrides(overrides)
    if max_outstanding is None and "max_outstanding" in overrides:
        max_outstanding = overrides.pop("max_outstanding")
    base = dict(CONVOLUTION_PRESETS["small"])
    base.update(_resolve_preset("convolution", CONVOLUTION_PRESETS, preset))

    params = dict(
        height=base["height"] if height is None else height,
        width=base["width"] if width is None else width,
        cin=base["cin"] if cin is None else cin,
        cout=base["cout"] if cout is None else cout,
        kernel=base["kernel"] if kernel is None else kernel,
        tile=base["tile"] if tile is None else tile,
        preset=preset,
        tile_cout=tile_cout,
        conv_stride=conv_stride,
        element_bytes=element_bytes,
        request_size=request_size,
        stride=stride,
        request_spacing=(base["request_spacing"] if request_spacing is None
                         else request_spacing),
        max_outstanding=(base["max_outstanding"] if max_outstanding is None
                         else max_outstanding),
        idle_gap=idle_gap,
        payload_seed=payload_seed,
        peak_flops=peak_flops,
        base_addr=base_addr,
        cache_line_size=cache_line_size,
        stream_align=stream_align,
    )
    defaults = _convolution_profile_dict(**params)
    return _profile("npu", defaults, overrides)


def build_gemm_profile(
    m=None,
    n=None,
    k=None,
    tile=None,
    *,
    preset=None,
    tile_m=None,
    tile_n=None,
    element_bytes=ELEMENT_BYTES,
    request_size=REQUEST_BYTES,
    stride=None,
    request_spacing=None,
    max_outstanding=None,
    idle_gap="0ns",
    payload_seed=0x6D,
    peak_flops=NPU_PEAK_FLOPS,
    base_addr=DEFAULT_AI_BASE,
    cache_line_size=REQUEST_BYTES,
    stream_align=DEFAULT_STREAM_ALIGN,
    **overrides,
):
    """Build a dynamically parameterized FP16 GEMM WorkloadProfile."""
    overrides = normalize_adaptive_overrides(overrides)
    if max_outstanding is None and "max_outstanding" in overrides:
        max_outstanding = overrides.pop("max_outstanding")
    base = dict(GEMM_PRESETS["small"])
    base.update(_resolve_preset("gemm", GEMM_PRESETS, preset))

    params = dict(
        m=base["m"] if m is None else m,
        n=base["n"] if n is None else n,
        k=base["k"] if k is None else k,
        tile=base["tile"] if tile is None else tile,
        preset=preset,
        tile_m=tile_m,
        tile_n=tile_n,
        element_bytes=element_bytes,
        request_size=request_size,
        stride=stride,
        request_spacing=(base["request_spacing"] if request_spacing is None
                         else request_spacing),
        max_outstanding=(base["max_outstanding"] if max_outstanding is None
                         else max_outstanding),
        idle_gap=idle_gap,
        payload_seed=payload_seed,
        peak_flops=peak_flops,
        base_addr=base_addr,
        cache_line_size=cache_line_size,
        stream_align=stream_align,
    )
    defaults = _gemm_profile_dict(**params)
    return _profile("npu", defaults, overrides)


def _convolution_defaults():
    return _convolution_profile_dict()


def _gemm_defaults():
    return _gemm_profile_dict()


def _attention_defaults():
    sequence = 128
    hidden = 80
    heads = 5
    head_dim = hidden // heads
    tile = 16
    query_elements = tile * head_dim
    key_value_elements = sequence * head_dim
    output_elements = tile * head_dim
    q_reads = _requests_for(query_elements)
    k_reads = _requests_for(key_value_elements)
    v_reads = _requests_for(key_value_elements)
    writes = _requests_for(output_elements)
    output_tiles = _ceil_div(sequence, tile) * heads
    flops = 4 * tile * sequence * head_dim + 5 * tile * sequence
    return dict(
        read_streams=("Q_tile", "K_sequence", "V_sequence"),
        write_streams=("attention_output",), input_base=0x800000,
        aux_base=0xA00000, state_base=0xC00000, output_base=0xE00000,
        region_size=0x4000, request_size=REQUEST_BYTES, stride=REQUEST_BYTES,
        burst_count=q_reads + k_reads + v_reads,
        read_burst_count=q_reads + k_reads + v_reads,
        write_burst_count=writes, request_spacing="1ns", max_outstanding=8,
        compute_delay=f"{_compute_delay_ns(flops)}ns", idle_gap="0ns",
        payload_seed=0xA7, traffic_style="attention",
        dimension0=sequence, dimension1=hidden, dimension2=head_dim,
        kernel_size=1, heads=heads, tile_size=tile,
        input_reads_per_block=q_reads, aux_reads_per_block=k_reads,
        state_reads_per_block=v_reads, work_blocks=output_tiles,
        traffic_formula="FP16 tiled attention: per head/query tile read Q[Tq,D] "
            "and K[S,D], V[S,D], then write O[Tq,D]; QK^T and probability*V "
            "are included in compute work. K/V are reloaded for each query tile.",
        traffic_model={
            "element_bytes": ELEMENT_BYTES, "sequence_length": sequence,
            "hidden_size": hidden, "heads": heads, "head_dimension": head_dim,
            "tile_shape": [tile, head_dim], "Q_tile_elements": query_elements,
            "nominal_input_bytes": 3 * sequence * hidden * ELEMENT_BYTES,
            "K_sequence_elements": key_value_elements,
            "V_sequence_elements": key_value_elements,
            "output_tile_elements": output_elements,
            "Q_tile_requests": q_reads, "K_sequence_requests": k_reads,
            "V_sequence_requests": v_reads, "output_tile_requests": writes,
            "npu_blocks": output_tiles, "flops_per_tile": flops,
            "peak_flops_per_second": NPU_PEAK_FLOPS,
            "cross_tile_reuse": "none; K/V are reloaded for each query tile",
        })


KERNEL_DEFAULTS = {
    "convolution": _convolution_defaults(),
    "attention": _attention_defaults(),
    "rnn": dict(
        read_streams=("input_timestep", "recurrent_weights", "hidden_state"),
        write_streams=("hidden_output",), input_base=0x900000,
        aux_base=0xA00000, state_base=0xB00000, output_base=0xC00000,
        region_size=0x4000, request_size=64, stride=64, burst_count=4,
        request_spacing="2ns", max_outstanding=8, compute_delay="75ns",
        idle_gap="0ns", payload_seed=0x52, traffic_style="rnn",
        dimension0=128, dimension1=256, dimension2=64, kernel_size=1,
        heads=1, tile_size=16),
    "gemm": _gemm_defaults(),
}


def _pop_aliased(mapping, canonical, aliases):
    found = []
    for key in (canonical, *aliases):
        if key in mapping:
            found.append((key, mapping.pop(key)))
    if not found:
        return None
    first_key, first_val = found[0]
    for other_key, other_val in found[1:]:
        if other_val != first_val:
            raise ValueError(
                f"conflicting overrides for {canonical}: "
                f"{first_key}={first_val!r} vs {other_key}={other_val!r}"
            )
    return first_val


_SHARED_BUILDER_KEYS = (
    "element_bytes",
    "request_size",
    "stride",
    "request_spacing",
    "max_outstanding",
    "idle_gap",
    "payload_seed",
    "peak_flops",
    "base_addr",
    "cache_line_size",
    "stream_align",
)


def _build_dynamic_kernel_profile(kernel, overrides):
    remaining = normalize_adaptive_overrides(overrides)
    preset = _pop_aliased(remaining, "preset", ("size",))

    builder_kwargs = {}
    if preset is not None:
        builder_kwargs["preset"] = preset
    for key in _SHARED_BUILDER_KEYS:
        if key in remaining:
            builder_kwargs[key] = remaining.pop(key)

    if kernel == "convolution":
        alias_map = (
            ("height", ("dimension0",)),
            ("width", ("dimension1",)),
            ("cin", ("channels_in", "dimension2")),
            ("cout", ("channels_out", "output_channels")),
            ("kernel", ("kernel_size", "filter_size")),
            ("tile", ("tile_size",)),
            ("tile_cout", ()),
            ("conv_stride", ()),
        )
        for canonical, aliases in alias_map:
            value = _pop_aliased(remaining, canonical, aliases)
            if value is not None:
                builder_kwargs[canonical] = value
        return build_convolution_profile(**builder_kwargs, **remaining)

    if kernel == "gemm":
        alias_map = (
            ("m", ("dimension0",)),
            ("n", ("dimension1",)),
            ("k", ("dimension2",)),
            ("tile", ("tile_size",)),
            ("tile_m", ()),
            ("tile_n", ()),
        )
        for canonical, aliases in alias_map:
            value = _pop_aliased(remaining, canonical, aliases)
            if value is not None:
                builder_kwargs[canonical] = value
        return build_gemm_profile(**builder_kwargs, **remaining)

    return _profile("npu", KERNEL_DEFAULTS[kernel], remaining)


def _resolve_role_profile(role, workload, kernel, overrides):
    if role not in ROLES:
        raise ValueError(f"unknown initiator role: {role}")
    if workload not in WORKLOADS:
        raise ValueError(f"unknown workload type: {workload}")
    if workload == "synthetic" or role != "npu":
        return _profile(role, ROLE_DEFAULTS[role], overrides)
    if kernel not in KERNELS:
        raise ValueError(f"unknown AI kernel: {kernel}")
    if kernel in ("convolution", "gemm"):
        return _build_dynamic_kernel_profile(kernel, overrides)
    return _profile(role, KERNEL_DEFAULTS[kernel], overrides)


def profile_for_role(role, workload="synthetic", kernel=None, **overrides):
    """Build one role profile for a workload in Configuration A."""
    return _resolve_role_profile(role, workload, kernel, overrides)


def profile_for_agent(agent, **overrides):
    """Compatibility resolver for historical role-only manifests."""
    if agent not in ROLES:
        raise ValueError(f"unknown workload agent: {agent}")
    return profile_for_role(agent, **overrides)


def resolve_profiles(workload="synthetic", kernel=None, initiators=None, preset=None):
    """Return role profiles for the fixed DSP+NPU+MCU Configuration A."""
    initiators = initiators or {}
    unknown = set(initiators) - set(ROLES)
    if unknown:
        raise ValueError("unknown initiator roles: " + ", ".join(sorted(unknown)))
    resolved = {}
    for role in ROLES:
        role_overrides = dict(initiators.get(role, {}))
        if (
            preset is not None
            and role == "npu"
            and workload == "ai_kernel"
            and kernel in ("convolution", "gemm")
            and "preset" not in role_overrides
            and "size" not in role_overrides
        ):
            role_overrides["preset"] = preset
        resolved[role] = _resolve_role_profile(role, workload, kernel, role_overrides)
    return resolved
