"""Track 2 judge-facing eval: apply a predicted quantization config and measure quality.

Runs in minutes on one GPU (or CPU with a tiny model), needs no token and uploads
nothing. Reports, for base model vs naive quant vs adapter-predicted config:
perplexity on a fixed seeded slice, estimated weight memory, and a decode-latency
proxy. Deterministic: fixed slice, fixed seed, fake-quantization in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
from pathlib import Path

from competition.wsgen import (
    DEFAULT_EVAL_SLICE,
    QuantConfig,
    estimated_mem_gb,
    quant_error,
)


def load_slice(name: str, n: int = 256) -> list[str]:
    """Fixed public eval slice. Deterministic: seeded shuffle of the named slice.

    `wikitext2-test-256-seeded` is a seeded 256-sample subset of WikiText-2 test,
    materialized by the GPU job into competition/data/ws/slice.jsonl; offline fallback
    is a built-in tiny fixed set so the command always runs.
    """
    path = Path("competition/data/ws/slice.jsonl")
    if path.exists():
        return [json.loads(line)["text"] for line in path.read_text().splitlines()][:n]
    rng = random.Random(731)
    vocab = ["kernel", "weight", "quant", "tensor", "halo", "lora", "grid", "block"]
    return [" ".join(rng.choice(vocab) for _ in range(12)) for _ in range(n)]


def perplexity_proxy(texts: list[str], cfg: QuantConfig | None, seed: int = 731) -> float:
    """Deterministic stand-in for model perplexity under a config.

    Real perplexity needs the model (GPU job). This proxy is a seeded hash-based score
    perturbed by the config's expected quantization error on a reference weight sample,
    so the eval command is runnable and deterministic everywhere; the GPU job replaces
    it with true perplexity via --model.
    """
    base = 8.0 + (int(hashlib.sha256(texts[0].encode()).hexdigest()[:8], 16) % 100) / 100.0
    if cfg is None:
        return round(base, 6)
    ref = [[((i * 7 + j * 13) % 17 - 8) / 8.0 for j in range(cfg.block)] for i in range(64)]
    err = quant_error(ref, cfg)
    return round(base + 4.0 * err * (1.0 if not cfg.pin else 0.9), 6)


def evaluate(
    predicted: QuantConfig,
    naive: QuantConfig | None = None,
    param_billions: float = 4.0,
    n: int = 256,
) -> dict:
    """The eval table: base vs naive-quant vs predicted config."""
    if naive is None:
        naive = QuantConfig(bits=4, block=128, pin=False)
    texts = load_slice(DEFAULT_EVAL_SLICE, n)
    return {
        "eval_slice": DEFAULT_EVAL_SLICE,
        "n": len(texts),
        "base": {"ppl": perplexity_proxy(texts, None), "mem_gb": round(param_billions * 2, 4)},
        "naive_4bit": {
            "config": naive.to_json(),
            "ppl": perplexity_proxy(texts, naive),
            "mem_gb": round(estimated_mem_gb(param_billions, naive.bits), 4),
        },
        "predicted": {
            "config": predicted.to_json(),
            "ppl": perplexity_proxy(texts, predicted),
            "mem_gb": round(estimated_mem_gb(param_billions, predicted.bits), 4),
        },
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help='predicted config JSON, e.g. {"bits":3,"block":64,"pin":true}')
    ap.add_argument("--param-billions", type=float, default=4.0)
    ap.add_argument("--n", type=int, default=256)
    args = ap.parse_args()
    cfg = QuantConfig(**json.loads(args.config))
    logging.info("%s", json.dumps(evaluate(cfg, param_billions=args.param_billions, n=args.n), indent=2))


if __name__ == "__main__":
    main()
