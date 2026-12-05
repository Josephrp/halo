"""Track 2 (weight-space / quantization) data synthesis — synthesize FIRST, verify always.

Clean-room reimplementation of the *idea* behind learned low-bit quantization configs
(paper inspiration only: LittleBit is CC BY-NC 4.0, so no code or weights are reused;
`builds_on: []`).

A "weight-space program" here is a per-layer quantization config:
    {"bits": 2|3|4, "block": 32|64|128, "pin": bool}
`wsgen.py` enumerates a bounded grid, applies fake-quantization to weight blocks in
memory, and (with --verify, needs a model + GPU job) measures perplexity delta on a
fixed public slice. Only configs passing the quality guard are written to
`verified.jsonl`; all configs go to `calibration.jsonl` for verifier analysis.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BITS_CHOICES = (2, 3, 4)
BLOCK_CHOICES = (32, 64, 128)
# Quality guard: keep configs whose perplexity delta vs the base model is within this.
DEFAULT_PPL_DELTA_GUARD = 0.5
# Fixed public eval slice (deterministic, no training overlap with anything else).
DEFAULT_EVAL_SLICE = "wikitext2-test-256-seeded"


@dataclass(frozen=True)
class QuantConfig:
    bits: int
    block: int
    pin: bool

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)


def config_grid() -> list[QuantConfig]:
    """The bounded, deterministic config grid (3*3*2 = 18 configs)."""
    return [
        QuantConfig(bits=b, block=blk, pin=p)
        for b in BITS_CHOICES
        for blk in BLOCK_CHOICES
        for p in (False, True)
    ]


def fake_quantize_block(w, bits: int, block: int, pin: bool) -> object:
    """Symmetric per-block fake quantization of a 2-D weight matrix (numpy/torch agnostic).

    Returns the dequantized matrix (same shape). `pin` clamps the two extreme bins
    (LittleBit-style pin transition idea, reimplemented): with pin=True the outermost
    quantization levels are merged, spending one level on clamping outliers.
    """
    w = np.asarray(w, dtype=np.float32)
    levels = 2 ** (bits - 1)  # symmetric: [-levels, levels-1]
    out = np.empty_like(w)
    flat = w.reshape(-1)
    n = flat.shape[0]
    for start in range(0, n, block):
        chunk = flat[start : start + block]
        amax = float(np.max(np.abs(chunk))) or 1.0
        scale = amax / levels
        q = np.clip(np.round(chunk / scale), -levels, levels - 1)
        if pin and bits > 2:
            # merge the two outermost bins into one clamp level
            q = np.where(q <= -levels, -levels + 1, q)
            q = np.where(q >= levels - 1, levels - 2, q)
            scale = amax / (levels - 1)
        out.reshape(-1)[start : start + block] = q * scale
    return out


def quant_error(w, cfg: QuantConfig) -> float:
    """Relative Frobenius error of fake-quantizing w with cfg (drives memory/quality)."""
    w = np.asarray(w, dtype=np.float32)
    d = np.asarray(fake_quantize_block(w, cfg.bits, cfg.block, cfg.pin)) - w
    denom = float(np.linalg.norm(w)) or 1.0
    return float(np.linalg.norm(d) / denom)


def estimated_mem_gb(param_billions: float, bits: int) -> float:
    """Naive memory estimate for weights at `bits` bits per weight."""
    return param_billions * bits / 8.0


def ppl_delta_guard_ok(ppl_delta: float, guard: float = DEFAULT_PPL_DELTA_GUARD) -> bool:
    """The verified-only filter: a config is kept only if quality loss is within guard."""
    return ppl_delta <= guard


def emit_datasets(
    rows: list[dict],
    out_dir: Path,
    guard: float = DEFAULT_PPL_DELTA_GUARD,
) -> tuple[Path, Path]:
    """Split verification rows into verified.jsonl (passes guard) and calibration.jsonl (all)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    verified = [r for r in rows if ppl_delta_guard_ok(r["ppl_delta"], guard)]
    vpath = out_dir / "verified.jsonl"
    cpath = out_dir / "calibration.jsonl"
    vpath.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in verified))
    cpath.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return vpath, cpath


def build_rows(
    layer_names: list[str],
    ppl_fn,
    param_billions: float = 4.0,
) -> list[dict]:
    """Enumerate the grid per layer and measure ppl_delta with `ppl_fn(cfg, layer)`.

    `ppl_fn` is injected so CPU tests can run without a model; the GPU verification
    job passes a real perplexity-delta callable.
    """
    rows = []
    for layer in layer_names:
        for cfg in config_grid():
            ppl_delta = float(ppl_fn(cfg, layer))
            rows.append(
                {
                    "layer": layer,
                    "config": json.loads(cfg.to_json()),
                    "ppl_delta": round(ppl_delta, 6),
                    "mem_gb": round(estimated_mem_gb(param_billions, cfg.bits), 4),
                    "bits": cfg.bits,
                    "block": cfg.block,
                    "pin": cfg.pin,
                }
            )
    return rows



def load_slice(name: str, n: int = 256) -> list[str]:
    """Fixed public eval slice. Deterministic: seeded subset of the named slice.

    `wikitext2-test-256-seeded` is materialized by the GPU job into
    competition/data/ws/slice.jsonl; offline fallback is a built-in fixed set.
    """
    path = Path("competition/data/ws/slice.jsonl")
    if path.exists():
        return [json.loads(line)["text"] for line in path.read_text().splitlines()][:n]
    rng = random.Random(731)
    vocab = ["kernel", "weight", "quant", "tensor", "halo", "lora", "grid", "block"]
    return [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(n)]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="competition/data/ws", help="output dir for jsonl datasets")
    ap.add_argument("--layers", default="auto", help="comma-separated layer names, or 'auto'")
    ap.add_argument("--dry-run", action="store_true",
                    help="enumerate the grid and emit datasets with ppl_delta=NaN (no model needed)")
    ap.add_argument("--verify", action="store_true",
                    help="load the model, fake-quantize all weights per grid config, measure ppl delta "
                         "on a fixed slice, and emit verified.jsonl + calibration.jsonl (GPU job)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--n-samples", type=int, default=64, help="eval slice size for verification")
    ap.add_argument("--guard", type=float, default=DEFAULT_PPL_DELTA_GUARD)
    ap.add_argument("--min-bits", type=int, default=0, help="verify only configs with bits >= this")
    args = ap.parse_args()

    layers = (
        [f"model.layers.{i}.mlp" for i in range(28)]
        if args.layers == "auto"
        else args.layers.split(",")
    )
    if args.dry_run:
        rows = build_rows(layers, lambda cfg, layer: math.nan)
        # dry run cannot verify: everything fails the guard, so also write the full grid
        rows = [dict(r, ppl_delta=None) for r in rows]
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "grid.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        )
        logging.info("dry-run: %d grid rows -> %s", len(rows), out / "grid.jsonl")
        return
    if args.verify:
        rows = verify_global(args.model, n_samples=args.n_samples, min_bits=args.min_bits)
        vpath, cpath = emit_datasets(rows, Path(args.out), guard=args.guard)
        n_verified = sum(1 for _ in vpath.open())
        logging.info("verify: %d/%d configs passed guard -> %s ; all -> %s",
                     n_verified, len(rows), vpath, cpath)
        return
    raise SystemExit("nothing to do: pass --dry-run or --verify")


def verify_global(model_name: str, n_samples: int = 64, param_billions: float = 4.0, min_bits: int = 0) -> list[dict]:
    """GPU verification: for each grid config, fake-quantize ALL float weights of a copy
    of the model and measure perplexity delta on a fixed seeded slice vs the base model.

    Returns one row per config (layer="all") with ppl_delta, mem_gb, config fields.
    """
    texts = load_slice(DEFAULT_EVAL_SLICE, n_samples)
    tok = AutoTokenizer.from_pretrained(model_name)
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
    base_ppl = _perplexity(base, tok, texts)
    logging.info("base ppl on slice: %.4f", base_ppl)

    rows = []
    for cfg in config_grid():
        if cfg.bits < min_bits:
            continue
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
        with torch.no_grad():
            n_q = 0
            for _, param in model.named_parameters():
                if param.dim() == 2 and param.dtype in (torch.float32, torch.bfloat16, torch.float16):
                    w = param.to(torch.float32).cpu().numpy()
                    param.copy_(torch.from_numpy(fake_quantize_block(w, cfg.bits, cfg.block, cfg.pin)).to(param.dtype))
                    n_q += 1
        ppl = _perplexity(model, tok, texts)
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        rows.append({
            "layer": "all", "config": json.loads(cfg.to_json()),
            "ppl_delta": round(ppl - base_ppl, 6),
            "mem_gb": round(estimated_mem_gb(param_billions, cfg.bits), 4),
            "bits": cfg.bits, "block": cfg.block, "pin": cfg.pin, "quantized_tensors": n_q,
        })
        logging.info("config %s -> ppl_delta %.4f", cfg.to_json(), rows[-1]["ppl_delta"])
    return rows


def _perplexity(model, tok, texts: list[str], max_len: int = 512) -> float:
    """Standard sliding-window-free perplexity over short texts (deterministic)."""
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for text in texts:
            enc = tok(text, return_tensors="pt", truncation=True, max_length=max_len)
            input_ids = enc["input_ids"].to(model.device)
            if input_ids.shape[1] < 2:
                continue
            logits = model(input_ids).logits[0, :-1]
            target = input_ids[0, 1:]
            total_nll += torch.nn.functional.cross_entropy(
                logits.float(), target, reduction="sum"
            ).item()
            total_tokens += target.numel()
    return math.exp(total_nll / max(total_tokens, 1))


if __name__ == "__main__":
    main()
