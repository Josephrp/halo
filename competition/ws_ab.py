"""Track 2 held-out block A/B evaluation harness.

Protocol (fixed before any F training so eval blocks are disjoint from training blocks):
  1. Freeze a seeded set of held-out 256-float blocks sampled from real 2-D weight matrices
     of a fixed model (default Qwen/Qwen3-0.6B). Publish as heldout_blocks.jsonl.
  2. Base and trained emitters each emit a quantized payload per block; every payload is
     checked by the procedural `payload_decode` verifier -> valid-payload rate + rel err.
  3. A checkpoint is assembled from the trained emitter's blocks (dequantize q*scale),
     written as int8 codes + fp32 scales; total bytes (codes + scales + metadata) measured.
  4. ppl of the assembled checkpoint on the fixed seeded WikiText-2 256 slice, next to the
     original model and a deterministic quantizer at the same config (same byte class).

Report: one table {emitter, valid_rate, rel_err, total_bytes, ppl, ppl_delta}.

CLI:
  python -m competition.ws_ab freeze-blocks --model Qwen/Qwen3-0.6B --n 64 --seed 4242 --out heldout_blocks.jsonl
  python -m competition.ws_ab emit --blocks heldout_blocks.jsonl --emit-cmd "..." --out emitted.jsonl
  python -m competition.ws_ab assemble --model ... --emitted emitted.jsonl --out-dir ckpt/
  python -m competition.ws_ab report --emitted ... --assembled ... --baseline ...
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

CHUNK = 256
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_SEED = 4242


# ---------------------------------------------------------------- held-out blocks

def select_block_indices(n_matrices: int, total_elems: list[int], n_blocks: int, seed: int,
                         chunk: int = CHUNK) -> list[tuple[int, int]]:
    """Deterministically choose (matrix_idx, flat_offset) for n_blocks chunks.

    Pure function — unit-testable without torch. Offsets are strided so blocks cover
    different matrices and regions; the same (seed, chunk) always yields the same set,
    and a different seed (used for training data) yields a disjoint set with overwhelming
    probability for large matrices.
    """
    rng = random.Random(seed)
    pool: list[tuple[int, int]] = []
    for mi, n in enumerate(total_elems):
        for off in range(0, max(0, n - chunk), chunk):
            pool.append((mi, off))
    rng.shuffle(pool)
    return pool[:n_blocks]


_E2M1_LUT = None  # 16-entry lookup: e2m1 bit pattern -> float
_E4M3_LUT = None  # 256-entry lookup: e4m3 uint8 -> float


def _e2m1_lut():
    global _E2M1_LUT
    if _E2M1_LUT is None:
        import numpy as np
        vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        _E2M1_LUT = np.array(vals + [-v for v in vals], dtype=np.float32)
    return _E2M1_LUT


def _e4m3_lut():
    global _E4M3_LUT
    if _E4M3_LUT is None:
        import numpy as np
        lut = np.zeros(256, dtype=np.float32)
        for u in range(256):
            sign = -1.0 if u & 0x80 else 1.0
            exp = (u >> 3) & 0xF
            man = u & 0x7
            if exp == 0:
                lut[u] = sign * (man / 8.0) * (2.0 ** -6)
            elif exp == 15 and man == 7:
                lut[u] = 0.0  # e4m3 NaN encodings: sanitize to 0 so downstream int casts never see NaN
            else:
                lut[u] = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        _E4M3_LUT = lut
    return _E4M3_LUT


def mxfp4_dequant(blocks, scales):
    """Dequantize an MXFP4 tensor (uint8 e2m1 blocks + uint8 e4m3 scales) to float32.

    blocks: (..., S, 16), scales: (..., S). Accepts numpy arrays or torch tensors.
    """
    import numpy as np
    b = blocks.cpu().numpy() if hasattr(blocks, "cpu") else np.asarray(blocks)
    s = scales.cpu().numpy() if hasattr(scales, "cpu") else np.asarray(scales)
    b = np.asarray(b, dtype=np.uint8)
    s = np.asarray(s, dtype=np.uint8)
    # MXFP4 packs two e2m1 nibbles per byte (high nibble = even element)
    hi = _e2m1_lut()[(b >> 4)]
    lo = _e2m1_lut()[(b & 0xF)]
    vals = np.stack((hi, lo), axis=-1)  # (..., S, 16, 2) -> (..., S, 32)
    return vals * _e4m3_lut()[s][..., None, None]


def freeze_blocks(model_name: str, n_blocks: int, seed: int, chunk: int = CHUNK,
                  include_mxfp4: bool = True) -> list[dict[str, Any]]:
    """Sample real float32 chunks from the model's matrices (torch/safetensors side).

    Eligible matrices: 2-D tensors with both dims >= chunk, plus (optionally) gpt-oss-style
    MXFP4 expert tensors (4-D uint8 ``*_blocks`` with a ``*_scales`` sibling), dequantized
    to float32 and treated as 2-D (leading, S*16). Only tensors that own a selected block
    are loaded into RAM, so large checkpoints (e.g. openai/gpt-oss-20b) work on one GPU.
    """

    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    import os
    snap = snapshot_download(model_name, token=os.environ.get("HF_TOKEN") or None)
    # Pass 1: header-only scan -> eligible matrices (name, shape, file, kind).
    mats: list[dict[str, Any]] = []
    for f in sorted(Path(snap).glob("*.safetensors")):
        with safe_open(str(f), framework="np") as sf:
            names = set(sf.keys())
            for name in names:
                sl = sf.get_slice(name)
                shape = tuple(sl.get_shape())
                dtype = str(sl.get_dtype())
                if len(shape) == 2 and min(shape) >= chunk:
                    mats.append({"name": name, "shape": shape, "file": str(f), "kind": "dense"})
                elif (include_mxfp4 and len(shape) == 4 and dtype in ("U8", "UINT8") and name.endswith("_blocks")
                      and name.replace("_blocks", "_scales") in names):
                    lead = 1
                    for d in shape[:-2]:
                        lead *= d
                    mats.append({"name": name, "shape": (lead, shape[-2] * shape[-1] * 2),
                                 "file": str(f), "kind": "mxfp4"})

    idx = select_block_indices(len(mats), [m["shape"][0] * m["shape"][1] for m in mats], n_blocks, seed, chunk)

    # Pass 2: load only the tensors that own a selected block.
    cache: dict[tuple[str, str], Any] = {}
    blocks = []
    for mi, off in idx:
        meta = mats[mi]
        key = (meta["file"], meta["name"])
        if key not in cache:
            with safe_open(meta["file"], framework="pt") as sf:
                t = sf.get_tensor(meta["name"])
                if meta["kind"] == "mxfp4":
                    sc = sf.get_tensor(meta["name"].replace("_blocks", "_scales"))
                    t = mxfp4_dequant(t, sc)
                    t = t.reshape(-1, t.shape[-2] * t.shape[-1] * 2) if t.ndim > 2 else t
                if hasattr(t, "float"):
                    t = t.float().cpu()
                else:
                    import numpy as np
                    t = np.asarray(t, dtype=np.float32)
                cache[key] = t
        flat = cache[key].reshape(-1)
        vals = [float(v) for v in flat[off : off + chunk]]
        blocks.append({"block_id": f"{meta['name']}#{off}", "layer": meta["name"], "offset": off,
                       "seed": seed, "chunk": vals})
    return blocks


# ---------------------------------------------------------------- emission

def emit_prompt(chunk: list[float], bits: int, block: int, pin: bool) -> str:
    return (
        "You are a weight-space encoder. Quantize the following 256 float32 values with config "
        f"bits={bits}, block={block}, pin={pin}. Reply with ONLY a JSON payload "
        '{"config": {...}, "blocks": [{"scale": s, "q": [...]}]} covering all 256 values in order.\n'
        "VALUES:\n" + json.dumps(chunk)
    )


def parse_payload(text: str) -> dict[str, Any]:
    """Extract the JSON payload from an emitter reply; raises ValueError if absent/invalid."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start : end + 1])


def payload_rel_err(payload: dict[str, Any], chunk: list[float], bits: int) -> float:
    """Dequantize payload and compute rel Frobenius error vs the real chunk (pure)."""
    blocks = payload.get("blocks", [])
    q_all = [q for b in blocks for q in b.get("q", [])]
    if len(q_all) != len(chunk):
        return math.inf
    levels = 2 ** (bits - 1)
    if any(not (-levels <= q <= levels - 1) for q in q_all):
        return math.inf
    decoded = [q * b["scale"] for b in blocks for q in b["q"]]
    num = math.sqrt(sum((d - r) ** 2 for d, r in zip(decoded, chunk)))
    den = math.sqrt(sum(r * r for r in chunk)) or 1.0
    return num / den


def valid_payload(payload: dict[str, Any], chunk: list[float], bits: int, tol: float = 1e-3) -> tuple[bool, float]:
    rel = payload_rel_err(payload, chunk, bits)
    return (rel <= tol), rel


# ---------------------------------------------------------------- byte accounting

def payload_bytes(payload: dict[str, Any]) -> int:
    """Total bytes of a payload: int8 codes + fp32 scales + JSON metadata overhead."""
    n_q = sum(len(b.get("q", [])) for b in payload.get("blocks", []))
    n_scales = len(payload.get("blocks", []))
    return n_q * 1 + n_scales * 4 + len(json.dumps(payload.get("config", {})))


def checkpoint_bytes(n_params: int, bits: int) -> int:
    """Deterministic quantizer checkpoint size: int8-coded values + fp32 per-block scales."""
    block = 64
    return n_params * 1 + math.ceil(n_params / block) * 4 + 4096  # +metadata slack


# ---------------------------------------------------------------- report

def ab_table(rows: list[dict[str, Any]]) -> str:
    cols = ["emitter", "valid_rate", "rel_err", "total_bytes", "ppl", "ppl_delta"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def summarize(emitted: list[dict[str, Any]], bits: int, chunk: int = CHUNK) -> dict[str, Any]:
    """valid_rate + mean rel err over emitted blocks (pure)."""
    vals = []
    for e in emitted:
        ok, rel = valid_payload(e["payload"], e["chunk"], bits)
        vals.append((ok, rel))
    n = len(vals) or 1
    return {
        "n_blocks": len(emitted),
        "valid_rate": sum(1 for ok, _ in vals if ok) / n,
        "rel_err": sum(r for _, r in vals if r != math.inf) / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze-blocks")
    f.add_argument("--model", default=DEFAULT_MODEL)
    f.add_argument("--n", type=int, default=64)
    f.add_argument("--seed", type=int, default=DEFAULT_SEED)
    f.add_argument("--out", type=Path, required=True)
    e = sub.add_parser("emit")
    e.add_argument("--blocks", type=Path, required=True)
    e.add_argument("--emit-cmd", required=True, help="shell command template with {prompt_file}")
    e.add_argument("--bits", type=int, default=4)
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--emitted", type=Path, required=True)
    s.add_argument("--bits", type=int, default=4)
    args = ap.parse_args()

    if args.cmd == "freeze-blocks":
        blocks = freeze_blocks(args.model, args.n, args.seed)
        args.out.write_text("".join(json.dumps(b, sort_keys=True) + "\n" for b in blocks), encoding="utf-8")
        print(f"froze {len(blocks)} held-out blocks -> {args.out}")
    elif args.cmd == "emit":
        import subprocess, tempfile
        blocks = [json.loads(l) for l in args.blocks.read_text(encoding="utf-8").splitlines() if l.strip()]
        out = []
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "prompt.txt"
            for b in blocks:
                pf.write_text(emit_prompt(b["chunk"], args.bits, 64, True), encoding="utf-8")
                r = subprocess.run(args.emit_cmd.format(prompt_file=str(pf)), shell=True,
                                   capture_output=True, text=True)
                try:
                    payload = parse_payload(r.stdout)
                except Exception as e:
                    payload = {"error": str(e), "raw": r.stdout[:2000]}
                out.append({"block_id": b["block_id"], "seed": b["seed"], "chunk": b["chunk"], "payload": payload})
        args.out.write_text("".join(json.dumps(o, sort_keys=True) + "\n" for o in out), encoding="utf-8")
        print(json.dumps(summarize(out, args.bits), indent=2))
    elif args.cmd == "summarize":
        emitted = [json.loads(l) for l in args.emitted.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(json.dumps(summarize(emitted, args.bits), indent=2))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------- correctors / match metrics

def payload_match_rate(payload: dict[str, Any], chunk: list[float], bits: int, block: int, pin: bool) -> float:
    """Fraction of emitted q codes exactly equal to the reference quantizer's codes (pure)."""
    try:
        from competition.wsgen import quantize_block_codes
    except Exception:
        import numpy as np
        levels = 2 ** (bits - 1)
        flat = np.asarray(chunk, dtype=np.float32).reshape(-1)
        ref_q = []
        for start in range(0, flat.shape[0], block):
            c = flat[start : start + block]
            amax = float(np.max(np.abs(c))) or 1.0
            q = np.clip(np.round(c / (amax / levels)), -levels, levels - 1)
            if pin and bits > 2:
                q = np.where(q <= -levels, -levels + 1, q)
                q = np.where(q >= levels - 1, levels - 2, q)
            ref_q.extend(int(v) for v in q)
        ref = ref_q
    else:
        ref, _ = quantize_block_codes(chunk, bits, block, pin)
        ref = [q for b in ref for q in b]
    q_all = [q for b in payload.get("blocks", []) for q in b.get("q", [])]
    if len(q_all) != len(ref):
        return 0.0
    return sum(1 for a, b in zip(q_all, ref) if a == b) / len(ref)


def payload_correct(payload: dict[str, Any], chunk: list[float], bits: int, block: int = 64) -> dict[str, Any]:
    """Procedural corrector: clip q to the valid range and recompute the optimal per-block
    scale (amax/(levels-1)), returning a corrected payload plus the achieved rel err vs the
    real chunk. Pure; no model involved."""
    import numpy as np
    levels = 2 ** (bits - 1)
    flat = np.asarray(chunk, dtype=np.float64)
    blocks = payload.get("blocks", [])
    q_all = [q for b in blocks for q in b.get("q", [])]
    out_blocks = []
    qi = 0
    for start in range(0, len(flat), block):
        cb = flat[start : start + block]
        qb = q_all[qi : qi + block]
        qi += block
        if not qb:
            break
        qb = [min(levels - 1, max(-levels, int(round(q)))) for q in qb]
        amax = float(np.max(np.abs(cb))) or 1.0
        scale = amax / (levels - 1)
        out_blocks.append({"scale": scale, "q": qb})
    dec = np.array([q * b["scale"] for b in out_blocks for q in b["q"]], dtype=np.float64)
    n = min(len(dec), len(flat))
    num = math.sqrt(float(np.sum((dec[:n] - flat[:n]) ** 2)))
    den = math.sqrt(float(np.sum(flat[:n] ** 2))) or 1.0
    return {"payload": {"config": payload.get("config", {}), "blocks": out_blocks},
            "rel_err": num / den, "n_values": n}


def emit_prompt_with_scale(chunk: list[float], bits: int, block: int, pin: bool) -> str:
    """Prompt variant that hands the model the scale (amax/(levels-1)); it only predicts codes."""
    import numpy as np
    levels = 2 ** (bits - 1)
    scales = []
    flat = np.asarray(chunk, dtype=np.float32)
    for start in range(0, len(flat), block):
        amax = float(np.max(np.abs(flat[start : start + block]))) or 1.0
        scales.append(amax / (levels - 1) if pin else amax / levels)
    return (
        "You are a weight-space encoder. Quantize the following 256 float32 values with config "
        f"bits={bits}, block={block}, pin={pin}. The per-block scales are FIXED: "
        f"{json.dumps(scales)} (block order). Reply with ONLY a JSON payload "
        '\'{"config": {...}, "blocks": [{"scale": s, "q": [...]}]}\' using those exact scales, '
        "covering all 256 values in order.\nVALUES:\n" + json.dumps(chunk)
    )
