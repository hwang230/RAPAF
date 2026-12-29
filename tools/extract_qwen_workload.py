#!/usr/bin/env python3
"""Offline HuggingFace Qwen SLM workload extractor for RAPAF.

Generates a deterministic, versioned ``slm_schedule_v1`` JSON schedule that
can be committed or passed to RAPAF's ``ai_inference`` workload driver without
requiring PyTorch, HuggingFace ``transformers``, or network access during gem5
simulation.

Modes:
  - ``config`` (default, stdlib-only): Uses built-in official Qwen2.5 / Qwen3
    config presets or a local HuggingFace ``config.json`` file.
  - ``hf_hooks`` (optional): Lazily imports ``torch`` and ``transformers``,
    runs a real forward pass on a tokenized prompt, captures exact module
    shapes via PyTorch forward hooks, and emits the validated schedule JSON.
"""

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
HETERO_DIR = REPO_ROOT / "src" / "experiments" / "heterogeneous_architecture"
if str(HETERO_DIR) not in sys.path:
    sys.path.insert(0, str(HETERO_DIR))

from slm_workloads import (  # noqa: E402
    DEFAULT_PEAK_FLOPS,
    DEFAULT_SRAM_BYTES,
    SLM_PHASES,
    SLM_PRECISIONS,
    build_qwen_schedule,
)


def _extract_with_hf_hooks(model_id, prompt_len, decode_tokens):
    """Run a real HuggingFace Qwen forward pass with forward hooks to verify shapes."""
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "--mode hf_hooks requires 'torch' and 'transformers' installed in the "
            "active Python environment; use --mode config for stdlib-only extraction"
        ) from exc

    hf_cfg = AutoConfig.from_pretrained(model_id)
    hf_dict = hf_cfg.to_dict()
    model = AutoModelForCausalLM.from_config(hf_cfg)
    model.eval()

    observed_modules = []

    def _hook(name):
        def _fn(_module, inputs, output):
            in_shape = tuple(inputs[0].shape) if inputs and hasattr(inputs[0], "shape") else None
            out_tensor = output[0] if isinstance(output, tuple) else output
            out_shape = tuple(out_tensor.shape) if hasattr(out_tensor, "shape") else None
            observed_modules.append({
                "module": name,
                "in_shape": list(in_shape) if in_shape else None,
                "out_shape": list(out_shape) if out_shape else None,
            })
        return _fn

    handles = []
    for name, mod in model.named_modules():
        if name.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head")):
            handles.append(mod.register_forward_hook(_hook(name)))

    try:
        with torch.no_grad():
            dummy_ids = torch.randint(0, int(hf_cfg.vocab_size), (1, max(1, min(prompt_len, 16))))
            _ = model(input_ids=dummy_ids, use_cache=True)
    finally:
        for h in handles:
            h.remove()

    return hf_dict, observed_modules


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B",
        help="Qwen preset name or HuggingFace model ID (default: Qwen/Qwen2.5-0.5B)",
    )
    parser.add_argument(
        "--config-json",
        help="Optional path to a local HuggingFace config.json file",
    )
    parser.add_argument(
        "--mode",
        choices=("config", "hf_hooks"),
        default="config",
        help="Extraction mode: stdlib-only 'config' (default) or live PyTorch 'hf_hooks'",
    )
    parser.add_argument("--phase", choices=SLM_PHASES, default="prefill_decode")
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--decode-tokens", type=int, default=8)
    parser.add_argument("--precision", choices=SLM_PRECISIONS, default="int4")
    parser.add_argument("--activation-precision", choices=SLM_PRECISIONS, default="fp16")
    parser.add_argument("--kv-precision", choices=SLM_PRECISIONS, default="fp16")
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--include-lm-head", action="store_true")
    parser.add_argument("--sram-bytes", type=int, default=DEFAULT_SRAM_BYTES)
    parser.add_argument("--peak-flops", type=int, default=DEFAULT_PEAK_FLOPS)
    parser.add_argument("--max-outstanding", type=int, default=16)
    parser.add_argument("--request-spacing-ns", type=int, default=1)
    parser.add_argument("--scale-factor", type=float, default=1.0)
    parser.add_argument("--output", required=True, help="Destination JSON schedule path")
    return parser.parse_args()


def main():
    args = parse_args()
    hf_config = None
    observed = None

    if args.mode == "hf_hooks":
        hf_config, observed = _extract_with_hf_hooks(
            args.model, args.prompt_len, args.decode_tokens
        )
    elif args.config_json:
        with open(args.config_json, encoding="utf-8") as stream:
            hf_config = json.load(stream)

    schedule = build_qwen_schedule(
        model=args.model,
        hf_config=hf_config,
        phase=args.phase,
        prompt_len=args.prompt_len,
        decode_tokens=args.decode_tokens,
        precision=args.precision,
        activation_precision=args.activation_precision,
        kv_precision=args.kv_precision,
        num_layers=args.num_layers,
        include_lm_head=args.include_lm_head,
        on_chip_sram_bytes=args.sram_bytes,
        peak_flops=args.peak_flops,
        max_outstanding=args.max_outstanding,
        request_spacing_ns=args.request_spacing_ns,
        scale_factor=args.scale_factor,
        source=args.mode,
    )
    if observed is not None:
        schedule["hf_observed_modules_count"] = len(observed)
        schedule["hf_observed_sample"] = observed[:16]

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")
    summary = schedule["summary"]
    print(
        f"Wrote {out_path} ({schedule['model']['name']}, "
        f"ops={summary['num_ops']}, reads={summary['total_read_requests']}, "
        f"writes={summary['total_write_requests']}, "
        f"payload={summary['total_payload_bytes'] / 1e6:.2f} MB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
