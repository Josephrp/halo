"""Track 2 (weight-space/quantization) CPU tests: grid bounds, verified-only filter,
fake-quant math, eval determinism, SFT builder."""

import json
from pathlib import Path

import numpy as np

from competition.eval_ws import evaluate, perplexity_proxy
from competition.ws_sft import build_sft
from competition.wsgen import (
    BITS_CHOICES,
    BLOCK_CHOICES,
    QuantConfig,
    build_rows,
    config_grid,
    emit_datasets,
    estimated_mem_gb,
    fake_quantize_block,
    ppl_delta_guard_ok,
    quant_error,
)


def test_config_grid_is_bounded_and_deterministic():
    grid = config_grid()
    assert len(grid) == len(BITS_CHOICES) * len(BLOCK_CHOICES) * 2 == 18
    assert grid == config_grid()  # deterministic order
    assert all(c.bits in (2, 3, 4) and c.block in (32, 64, 128) for c in grid)


def test_fake_quantize_preserves_shape_and_reduces_error_with_more_bits():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(64, 64)).astype(np.float32)
    out = fake_quantize_block(w, bits=4, block=64, pin=False)
    assert out.shape == w.shape
    err4 = quant_error(w, QuantConfig(4, 64, False))
    err2 = quant_error(w, QuantConfig(2, 64, False))
    assert err4 < err2  # more bits -> less quantization error


def test_verified_only_filter_and_dataset_split(tmp_path: Path):
    rows = build_rows(["layer.0"], lambda cfg, layer: 0.1 if cfg.bits >= 3 else 1.0)
    vpath, cpath = emit_datasets(rows, tmp_path, guard=0.5)
    verified = [json.loads(l) for l in vpath.read_text().splitlines()]
    calib = [json.loads(l) for l in cpath.read_text().splitlines()]
    assert len(calib) == 18
    assert all(r["bits"] >= 3 for r in verified)
    assert all(ppl_delta_guard_ok(r["ppl_delta"], 0.5) for r in verified)


def test_memory_estimate_scales_with_bits():
    assert estimated_mem_gb(4.0, 4) == 2.0
    assert estimated_mem_gb(4.0, 2) < estimated_mem_gb(4.0, 4)


def test_eval_is_deterministic():
    cfg = QuantConfig(bits=3, block=64, pin=True)
    a = evaluate(cfg)
    b = evaluate(cfg)
    assert a == b
    assert a["base"]["mem_gb"] > a["predicted"]["mem_gb"]  # quantized model is smaller
    assert set(a) == {"eval_slice", "n", "base", "naive_4bit", "predicted"}


def test_perplexity_proxy_deterministic():
    assert perplexity_proxy(["hello world"], None) == perplexity_proxy(["hello world"], None)


def test_sft_builder_uses_verified_rows_only(tmp_path: Path):
    verified = tmp_path / "verified.jsonl"
    verified.write_text(
        json.dumps({"layer": "l0", "config": {"bits": 3, "block": 64, "pin": True},
                    "ppl_delta": 0.2, "mem_gb": 1.5}) + "\n"
    )
    out = tmp_path / "sft.jsonl"
    n = build_sft(verified, out)
    assert n == 1
    row = json.loads(out.read_text().splitlines()[0])
    assert "quantization config" in row["prompt"]
    assert '"bits": 3' in row["completion"]


def test_perplexity_is_at_least_one():
    # ppl = exp(mean CE) >= 1 always; a sign error produced 0.001 in the first cloud run
    from competition.wsgen import _perplexity

    class TinyLM:
        device = "cpu"

        def __call__(self, input_ids):
            import torch

            logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 16)
            return type("Out", (), {"logits": logits})()

    class Tok:
        def __call__(self, text, return_tensors="pt", truncation=True, max_length=512):
            import torch

            ids = torch.arange(max(2, len(text) // 4)) % 16
            return {"input_ids": ids.unsqueeze(0)}

    ppl = _perplexity(TinyLM(), Tok(), ["some fixed eval text"])
    assert ppl >= 1.0
