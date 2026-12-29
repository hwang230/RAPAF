"""SLM (Small Language Model) inference workload modeling and schedule helpers.

Stdlib-only module used by both the offline HuggingFace Qwen extractor
(``tools/extract_qwen_workload.py``) and RAPAF's simulation runtime
(``workloads.py``, ``run_dsp.py``, ``experiments.py``).

Models heterogeneous transformer inference phases (prefill and autoregressive
decode with Grouped-Query Attention, SwiGLU MLP, RMSNorm, KV-cache growth,
and optional LM head) into a deterministic ``slm_schedule_v1`` operator list
executed by ``SlmInitiator``.
"""

import json
import math
import pathlib

REQUEST_BYTES = 64
DEFAULT_SLM_BASE = 0x100000  # 1 MiB, strictly above DSP/MCU regions
DEFAULT_WINDOW_ALIGN = 0x1000  # 4 KiB page alignment (multiple of 64B HBM2 stripe)
DEFAULT_PEAK_FLOPS = 1_000_000_000_000  # 1 TFLOP/s common baseline
DEFAULT_SRAM_BYTES = 524_288  # 512 KiB on-chip activation/tile SRAM

SLM_SCHEMA_VERSION = 1
SLM_PHASES = ("prefill", "decode", "prefill_decode")
SLM_PRECISIONS = ("fp16", "int8", "int4")
SLM_VERIFY_MODES = ("sampled", "none", "final")

PRECISION_BYTES = {
    "fp16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}

# Official HuggingFace config.json parameters for Qwen SLM family models.
QWEN_MODEL_PRESETS = {
    "qwen2.5-0.5b": {
        "name": "Qwen/Qwen2.5-0.5B",
        "model_type": "qwen2",
        "hidden_size": 896,
        "intermediate_size": 4864,
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": True,
    },
    "qwen2.5-1.5b": {
        "name": "Qwen/Qwen2.5-1.5B",
        "model_type": "qwen2",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": True,
    },
    "qwen3-0.6b": {
        "name": "Qwen/Qwen3-0.6B",
        "model_type": "qwen3",
        "hidden_size": 1024,
        "intermediate_size": 3072,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": True,
    },
}

MODEL_ALIASES = {
    "qwen/qwen2.5-0.5b": "qwen2.5-0.5b",
    "qwen/qwen2.5-0.5b-instruct": "qwen2.5-0.5b",
    "qwen2.5-0.5b": "qwen2.5-0.5b",
    "qwen/qwen2.5-1.5b": "qwen2.5-1.5b",
    "qwen/qwen2.5-1.5b-instruct": "qwen2.5-1.5b",
    "qwen2.5-1.5b": "qwen2.5-1.5b",
    "qwen/qwen3-0.6b": "qwen3-0.6b",
    "qwen3-0.6b": "qwen3-0.6b",
}


def _ceil_div(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def _align_up(value, alignment):
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return _ceil_div(value, alignment) * alignment


def _align_down(value, alignment):
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return (value // alignment) * alignment


def _req_count(num_bytes, request_size=REQUEST_BYTES, scale_factor=1.0, allow_zero=False):
    if num_bytes <= 0:
        return 0 if allow_zero else 1
    scaled = int(math.ceil(num_bytes * scale_factor))
    if scaled <= 0:
        return 0 if allow_zero else 1
    return max(0 if allow_zero else 1, _ceil_div(scaled, request_size))


def _delay_ns(flops, peak_flops=DEFAULT_PEAK_FLOPS, scale_factor=1.0):
    scaled_flops = max(1.0, flops * scale_factor)
    return max(1, int(math.ceil(scaled_flops * 1_000_000_000.0 / peak_flops)))


def resolve_model_config(model_name=None, hf_config=None):
    """Resolve a Qwen model config dict from a preset name or HF config.json dict."""
    if hf_config is not None:
        if not isinstance(hf_config, dict):
            raise ValueError("hf_config must be a dict")
        hidden = int(hf_config["hidden_size"])
        intermediate = int(hf_config["intermediate_size"])
        layers = int(hf_config["num_hidden_layers"])
        q_heads = int(hf_config["num_attention_heads"])
        kv_heads = int(hf_config.get("num_key_value_heads", q_heads))
        head_dim = int(hf_config.get("head_dim", hidden // q_heads))
        vocab = int(hf_config["vocab_size"])
        return {
            "name": model_name or hf_config.get("_name_or_path", "custom-qwen"),
            "model_type": hf_config.get("model_type", "qwen2"),
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "vocab_size": vocab,
            "max_position_embeddings": int(hf_config.get("max_position_embeddings", 32768)),
            "tie_word_embeddings": bool(hf_config.get("tie_word_embeddings", True)),
        }

    key = (model_name or "qwen2.5-0.5b").strip().lower()
    canonical = MODEL_ALIASES.get(key)
    if canonical is None:
        valid = ", ".join(sorted(QWEN_MODEL_PRESETS))
        raise ValueError(
            f"unknown Qwen SLM preset {model_name!r} (expected one of: {valid}, "
            "or pass an explicit HF config.json / schedule file)"
        )
    return dict(QWEN_MODEL_PRESETS[canonical])


def _gemm_weight_reload_factor(seq_len, n_out, k_in, act_bytes, sram_bytes):
    """Estimate weight reload passes when activation tiles exceed on-chip SRAM."""
    if seq_len <= 1:
        return 1
    tile_bytes = (seq_len * k_in + seq_len * n_out) * act_bytes
    if tile_bytes <= sram_bytes:
        return 1
    # Streaming sequence tiles of length T_seq that fit in half the SRAM budget.
    half_sram = max(4096, sram_bytes // 2)
    tokens_per_tile = max(1, int(half_sram // max(1, (k_in + n_out) * act_bytes)))
    return max(1, _ceil_div(seq_len, tokens_per_tile))


def build_qwen_schedule(
    *,
    model="qwen2.5-0.5b",
    hf_config=None,
    phase="prefill_decode",
    prompt_len=128,
    decode_tokens=8,
    precision="int4",
    activation_precision="fp16",
    kv_precision="fp16",
    num_layers=2,
    include_lm_head=False,
    on_chip_sram_bytes=DEFAULT_SRAM_BYTES,
    peak_flops=DEFAULT_PEAK_FLOPS,
    request_size=REQUEST_BYTES,
    stride=REQUEST_BYTES,
    max_outstanding=16,
    request_spacing_ns=1,
    scale_factor=1.0,
    source="config",
):
    """Build a deterministic ``slm_schedule_v1`` operator schedule for a Qwen SLM."""
    if phase not in SLM_PHASES:
        raise ValueError(f"unsupported SLM phase {phase!r} (expected one of: {', '.join(SLM_PHASES)})")
    if precision not in PRECISION_BYTES:
        raise ValueError(f"unsupported weight precision {precision!r} (expected one of: {', '.join(SLM_PRECISIONS)})")
    if activation_precision not in PRECISION_BYTES:
        raise ValueError(f"unsupported activation_precision {activation_precision!r}")
    if kv_precision not in PRECISION_BYTES:
        raise ValueError(f"unsupported kv_precision {kv_precision!r}")
    if prompt_len <= 0:
        raise ValueError("prompt_len must be positive")
    if decode_tokens < 0 or (phase in ("decode", "prefill_decode") and decode_tokens <= 0):
        raise ValueError("decode_tokens must be positive for decode / prefill_decode")
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if request_size <= 0 or stride < request_size:
        raise ValueError("stride must cover positive request_size")
    if max_outstanding <= 0 or request_spacing_ns <= 0:
        raise ValueError("max_outstanding and request_spacing_ns must be positive")
    if not (0.0 < scale_factor <= 1.0):
        raise ValueError("scale_factor must be in (0.0, 1.0]")

    cfg = resolve_model_config(model, hf_config=hf_config)
    layers_total = cfg["num_hidden_layers"]
    layers_sim = min(int(num_layers), layers_total)

    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_q = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    d_head = cfg["head_dim"]
    q_dim = n_q * d_head
    kv_dim = n_kv * d_head
    vocab = cfg["vocab_size"]

    w_bytes = PRECISION_BYTES[precision]
    a_bytes = PRECISION_BYTES[activation_precision]
    kv_bytes = PRECISION_BYTES[kv_precision]

    ops = []
    op_id = 0

    def add_op(
        phase_name,
        layer_idx,
        step_idx,
        op_name,
        *,
        weight_bytes_vol,
        act_read_bytes_vol,
        kv_read_bytes_vol,
        out_write_bytes_vol,
        kv_write_bytes_vol,
        flops,
    ):
        nonlocal op_id
        w_reqs = _req_count(weight_bytes_vol, request_size, scale_factor, allow_zero=True)
        a_reqs = _req_count(act_read_bytes_vol, request_size, scale_factor, allow_zero=True)
        kv_r_reqs = _req_count(kv_read_bytes_vol, request_size, scale_factor, allow_zero=True)
        if w_reqs + a_reqs + kv_r_reqs == 0:
            a_reqs = 1
        out_w_reqs = _req_count(out_write_bytes_vol, request_size, scale_factor, allow_zero=True)
        kv_w_reqs = _req_count(kv_write_bytes_vol, request_size, scale_factor, allow_zero=True)
        if out_w_reqs + kv_w_reqs == 0:
            out_w_reqs = 1
        ops.append({
            "op_id": op_id,
            "phase": phase_name,
            "layer": layer_idx,
            "step": step_idx,
            "op_name": op_name,
            "weight_reads": w_reqs,
            "activation_reads": a_reqs,
            "kv_reads": kv_r_reqs,
            "output_writes": out_w_reqs,
            "kv_writes": kv_w_reqs,
            "compute_delay_ns": _delay_ns(flops, peak_flops, scale_factor),
            "request_size": int(request_size),
            "stride": int(stride),
            "max_outstanding": int(max_outstanding),
            "request_spacing_ns": int(request_spacing_ns),
        })
        op_id += 1

    def emit_transformer_pass(phase_name, seq_len, kv_ctx_len, step_idx):
        for layer_idx in range(layers_sim):
            # 1. RMSNorm + QKV projection (GQA: Q=n_q*d, K=n_kv*d, V=n_kv*d)
            qkv_out_dim = q_dim + 2 * kv_dim
            reload_qkv = _gemm_weight_reload_factor(seq_len, qkv_out_dim, h, a_bytes, on_chip_sram_bytes)
            add_op(
                phase_name, layer_idx, step_idx, "qkv_proj",
                weight_bytes_vol=h * qkv_out_dim * w_bytes * reload_qkv,
                act_read_bytes_vol=seq_len * h * a_bytes,
                kv_read_bytes_vol=0,
                out_write_bytes_vol=seq_len * qkv_out_dim * a_bytes,
                kv_write_bytes_vol=0,
                flops=2 * seq_len * h * qkv_out_dim + 4 * seq_len * h,
            )

            # 2. RoPE + Grouped-Query Attention + KV-cache access
            # Prefill writes prompt K/V to cache; decode reads (prompt + t) K/V and appends 1 token.
            kv_read_vol = 0 if phase_name == "prefill" else 2 * kv_ctx_len * kv_dim * kv_bytes
            kv_write_vol = 2 * seq_len * kv_dim * kv_bytes
            attn_flops = 4 * seq_len * kv_ctx_len * q_dim + 5 * n_q * seq_len * kv_ctx_len
            add_op(
                phase_name, layer_idx, step_idx, "gqa_attn",
                weight_bytes_vol=0,
                act_read_bytes_vol=seq_len * (q_dim + (2 * kv_dim if phase_name == "prefill" else 0)) * a_bytes,
                kv_read_bytes_vol=kv_read_vol,
                out_write_bytes_vol=seq_len * q_dim * a_bytes,
                kv_write_bytes_vol=kv_write_vol,
                flops=attn_flops,
            )

            # 3. Attention output projection (O-proj) + residual
            reload_o = _gemm_weight_reload_factor(seq_len, h, q_dim, a_bytes, on_chip_sram_bytes)
            add_op(
                phase_name, layer_idx, step_idx, "o_proj",
                weight_bytes_vol=q_dim * h * w_bytes * reload_o,
                act_read_bytes_vol=seq_len * (q_dim + h) * a_bytes,
                kv_read_bytes_vol=0,
                out_write_bytes_vol=seq_len * h * a_bytes,
                kv_write_bytes_vol=0,
                flops=2 * seq_len * q_dim * h + seq_len * h,
            )

            # 4. RMSNorm + SwiGLU MLP (gate_proj, up_proj, down_proj) + residual
            reload_mlp = _gemm_weight_reload_factor(seq_len, inter, h, a_bytes, on_chip_sram_bytes)
            mlp_spill = (
                2 * seq_len * inter * a_bytes
                if seq_len * inter * a_bytes > on_chip_sram_bytes
                else 0
            )
            add_op(
                phase_name, layer_idx, step_idx, "swiglu_mlp",
                weight_bytes_vol=3 * h * inter * w_bytes * reload_mlp,
                act_read_bytes_vol=seq_len * h * a_bytes + mlp_spill,
                kv_read_bytes_vol=0,
                out_write_bytes_vol=seq_len * h * a_bytes + (mlp_spill // 2),
                kv_write_bytes_vol=0,
                flops=6 * seq_len * h * inter + 4 * seq_len * inter,
            )

        if include_lm_head:
            # Final RMSNorm + LM Head logit projection for the next token (seq_len=1).
            add_op(
                phase_name, layers_sim, step_idx, "lm_head",
                weight_bytes_vol=h * vocab * w_bytes,
                act_read_bytes_vol=h * a_bytes,
                kv_read_bytes_vol=0,
                out_write_bytes_vol=vocab * a_bytes,
                kv_write_bytes_vol=0,
                flops=2 * h * vocab,
            )

    if phase in ("prefill", "prefill_decode"):
        emit_transformer_pass("prefill", prompt_len, prompt_len, 0)

    if phase in ("decode", "prefill_decode"):
        for step in range(decode_tokens):
            ctx_len = prompt_len + step + 1
            emit_transformer_pass("decode", 1, ctx_len, step)

    total_reads = sum(op["weight_reads"] + op["activation_reads"] + op["kv_reads"] for op in ops)
    total_writes = sum(op["output_writes"] + op["kv_writes"] for op in ops)
    prefill_ops = sum(1 for op in ops if op["phase"] == "prefill")
    decode_ops = sum(1 for op in ops if op["phase"] == "decode")

    return {
        "schema_version": SLM_SCHEMA_VERSION,
        "source": source,
        "model": {
            "name": cfg["name"],
            "model_type": cfg["model_type"],
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers_total": layers_total,
            "num_hidden_layers_simulated": layers_sim,
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": d_head,
            "vocab_size": vocab,
        },
        "inference": {
            "phase": phase,
            "prompt_len": int(prompt_len),
            "decode_tokens": int(decode_tokens),
            "precision": precision,
            "activation_precision": activation_precision,
            "kv_precision": kv_precision,
            "include_lm_head": bool(include_lm_head),
            "on_chip_sram_bytes": int(on_chip_sram_bytes),
            "peak_flops": int(peak_flops),
            "scale_factor": float(scale_factor),
        },
        "summary": {
            "num_ops": len(ops),
            "prefill_ops": prefill_ops,
            "decode_ops": decode_ops,
            "total_read_requests": total_reads,
            "total_write_requests": total_writes,
            "total_payload_bytes": (total_reads + total_writes) * request_size,
        },
        "ops": ops,
    }


def validate_slm_schedule(schedule):
    """Validate an ``slm_schedule_v1`` schedule dict and return it."""
    if not isinstance(schedule, dict):
        raise ValueError("SLM schedule must be a JSON object")
    if schedule.get("schema_version") != SLM_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported SLM schedule schema_version: {schedule.get('schema_version')!r}"
        )
    ops = schedule.get("ops")
    if not isinstance(ops, list) or not ops:
        raise ValueError("SLM schedule must contain a non-empty 'ops' list")
    required_int_fields = (
        "op_id", "layer", "step", "weight_reads", "activation_reads",
        "kv_reads", "output_writes", "kv_writes", "compute_delay_ns",
        "request_size", "stride", "max_outstanding", "request_spacing_ns",
    )
    for idx, op in enumerate(ops):
        if not isinstance(op, dict):
            raise ValueError(f"SLM op[{idx}] must be an object")
        for field in ("phase", "op_name"):
            if not isinstance(op.get(field), str) or not op[field].strip():
                raise ValueError(f"SLM op[{idx}] missing non-empty {field!r}")
        for field in required_int_fields:
            val = op.get(field)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"SLM op[{idx}].{field} must be a non-negative integer")
        if op["request_size"] <= 0 or op["stride"] < op["request_size"]:
            raise ValueError(f"SLM op[{idx}]: stride must cover positive request_size")
        if op["max_outstanding"] <= 0 or op["request_spacing_ns"] <= 0:
            raise ValueError(f"SLM op[{idx}]: max_outstanding and request_spacing_ns must be positive")
        if op["weight_reads"] + op["activation_reads"] + op["kv_reads"] <= 0:
            raise ValueError(f"SLM op[{idx}]: total read requests must be positive")
        if op["output_writes"] + op["kv_writes"] <= 0:
            raise ValueError(f"SLM op[{idx}]: total write requests must be positive")
    return schedule


def load_slm_schedule(path):
    """Load and validate an ``slm_schedule_v1`` JSON file."""
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    return validate_slm_schedule(data)


def compute_slm_window_layout(
    mem_size_bytes,
    *,
    base_addr=DEFAULT_SLM_BASE,
    cache_line_size=REQUEST_BYTES,
    window_align=DEFAULT_WINDOW_ALIGN,
):
    """Partition ``[base_addr, mem_size_bytes)`` into 4 non-overlapping aligned SLM windows.

    Regions:
      - weight window (50% of available span)
      - kv-cache window (20% of available span)
      - activation window (15% of available span)
      - output window (15% of available span)

    All bases and window sizes are multiples of ``window_align`` (4 KiB),
    which is strictly a multiple of 64B cache lines and 64B HBM2 stripes.
    """
    if window_align % cache_line_size != 0 or window_align % 64 != 0:
        raise ValueError("window_align must be a multiple of cache_line_size and 64")
    start = _align_up(base_addr, window_align)
    min_window = max(window_align * 16, 65536)  # >= 64 KiB per window
    min_total = start + 4 * min_window
    if mem_size_bytes < min_total:
        raise ValueError(
            f"mem_size ({mem_size_bytes} bytes) is too small for SLM windows "
            f"(requires at least {min_total} bytes above base {hex(start)})"
        )

    avail = _align_down(mem_size_bytes - start, window_align)
    weight_size = max(min_window, _align_down(int(avail * 0.50), window_align))
    kv_size = max(min_window, _align_down(int(avail * 0.20), window_align))
    act_size = max(min_window, _align_down(int(avail * 0.15), window_align))
    out_size = _align_down(avail - weight_size - kv_size - act_size, window_align)
    if out_size < min_window:
        raise ValueError(
            f"mem_size ({mem_size_bytes} bytes) cannot fit all four SLM windows"
        )

    weight_base = start
    act_base = weight_base + weight_size
    kv_base = act_base + act_size
    output_base = kv_base + kv_size
    end_addr = output_base + out_size

    return {
        "weight_base": weight_base,
        "weight_window_size": weight_size,
        "act_base": act_base,
        "act_window_size": act_size,
        "kv_base": kv_base,
        "kv_window_size": kv_size,
        "output_base": output_base,
        "output_window_size": out_size,
        "required_memory_bytes": end_addr,
    }


def write_slm_schedule_tsv(schedule, output_path, *, max_outstanding_override=None,
                           request_spacing_ns_override=None):
    """Serialize validated schedule ops to a flat TSV file consumed by C++ SlmInitiator."""
    validate_slm_schedule(schedule)
    path = pathlib.Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "op_id\tphase\tlayer\tstep\top_name\tweight_reads\tactivation_reads\t"
        "kv_reads\toutput_writes\tkv_writes\tcompute_delay_ns\trequest_size\t"
        "stride\tmax_outstanding\trequest_spacing_ns\n"
    )
    lines = [header]
    for op in schedule["ops"]:
        mo = max_outstanding_override if max_outstanding_override is not None else op["max_outstanding"]
        rs = request_spacing_ns_override if request_spacing_ns_override is not None else op["request_spacing_ns"]
        lines.append(
            f"{op['op_id']}\t{op['phase']}\t{op['layer']}\t{op['step']}\t{op['op_name']}\t"
            f"{op['weight_reads']}\t{op['activation_reads']}\t{op['kv_reads']}\t"
            f"{op['output_writes']}\t{op['kv_writes']}\t{op['compute_delay_ns']}\t"
            f"{op['request_size']}\t{op['stride']}\t{int(mo)}\t{int(rs)}\n"
        )
    path.write_text("".join(lines), encoding="utf-8")
    return path
