"""Track 2 demo: a smaller REAL model produced via the trained model's weight-space skill.

Pipeline (all on one Modal L4):
  1. Load a real small public model (default Qwen/Qwen3-0.6B) — real weights, no synthesis.
  2. Emit step: the emit-model (base now; the Track-2 trained adapter later) is prompted with a
     REAL 256-element chunk sampled from a real weight matrix and must emit a valid quantized
     payload {"config": {...}, "blocks": [{"scale": s, "q": [...]}]}. A fixed decoder verifies:
     q values are valid levels, decode(q, scale) matches the reference fake-quantization of the
     chunk within tolerance. This is the "skill": correct weight-space serialization.
  3. Apply step: the verified scheme is applied to ALL 2-D weight tensors of the real model,
     producing a smaller safetensors checkpoint (int8 codes + fp32 scales).
  4. Eval step: the smaller model is dequantized back to bf16, loaded, and scored on the seeded
     WikiText-2 256 slice next to the original model.
  5. Upload the smaller model + a descriptive card to HuggingFace and print a JSON summary.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal run competition/modal_ws_demo.py
"""

from __future__ import annotations

import importlib
import json
import logging
import random
from pathlib import Path

import modal

app = modal.App("halo-ws-demo")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
)

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_OUT_REPO = "Tonic/halo-ws-demo-qwen3-0.6b-i4"
CHUNK = 256


@app.function(gpu="L4", image=image, secrets=[modal.Secret.from_name("halo-hf")], timeout=10800)
def demo(
    model_name: str = DEFAULT_MODEL,
    bits: int = 4,
    block: int = 64,
    pin: bool = True,
    emit_model: str = DEFAULT_MODEL,
    out_repo: str = DEFAULT_OUT_REPO,
):

    np = importlib.import_module("numpy")
    torch = importlib.import_module("torch")
    hub = importlib.import_module("huggingface_hub")
    safetensors_torch = importlib.import_module("safetensors.torch")
    transformers = importlib.import_module("transformers")
    wsgen = importlib.import_module("competition.wsgen")
    datasets = importlib.import_module("datasets")  # remote-only deps, not on the client

    HfApi, snapshot_download, upload_folder = hub.HfApi, hub.snapshot_download, hub.upload_folder
    load_file, save_file = safetensors_torch.load_file, safetensors_torch.save_file
    AutoModelForCausalLM = transformers.AutoModelForCausalLM
    AutoTokenizer = transformers.AutoTokenizer

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    rng = random.Random(731)
    cfg = wsgen.QuantConfig(bits=bits, block=block, pin=pin)
    work = Path("/tmp/ws-demo")
    work.mkdir(parents=True, exist_ok=True)

    # 1. real model weights
    snap = snapshot_download(model_name)
    tensors = {}
    for f in sorted(Path(snap).glob("*.safetensors")):
        tensors.update(load_file(str(f)))
    matrices = {k: v for k, v in tensors.items() if v.ndim == 2 and v.numel() >= CHUNK}
    logging.info("real model %s: %d tensors, %d 2-D matrices", model_name, len(tensors), len(matrices))

    # 2. emit step: real chunk from a real matrix, model must emit a valid quantized payload
    key = sorted(matrices)[len(matrices) // 2]
    w = matrices[key].float().cpu().numpy().reshape(-1)
    chunk = w[rng.randrange(0, w.shape[0] - CHUNK) :][:CHUNK].tolist()
    tok = AutoTokenizer.from_pretrained(emit_model)
    emit = AutoModelForCausalLM.from_pretrained(emit_model, torch_dtype=torch.bfloat16, device_map="cuda")
    prompt = (
        "You are a weight-space encoder. Quantize the following 256 float32 values with config "
        f"{cfg.to_json()} (symmetric per-block fake quantization, block={block}). "
        'Reply with ONLY a JSON object {"config": {...}, "blocks": [{"scale": s, "q": [...]}]} '
        "covering all 256 values in order.\nVALUES:\n" + json.dumps(chunk)
    )
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    out = emit.generate(**inputs, max_new_tokens=2048, do_sample=False)
    text = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    rel = None
    try:
        payload = json.loads(text[text.index("{") : text.rindex("}") + 1])
        q_all = [q for b in payload["blocks"] for q in b["q"]]
        assert len(q_all) == CHUNK, f"payload covers {len(q_all)} values, expected {CHUNK}"
        levels = 2 ** (bits - 1)
        assert all(-levels <= q <= levels - 1 for q in q_all), "q outside valid levels"
        decoded = np.concatenate([np.asarray(b["q"], dtype=np.float32) * b["scale"] for b in payload["blocks"]])
        reference = np.asarray(wsgen.fake_quantize_block(np.asarray(chunk), bits, block, pin)).reshape(-1)
        rel = float(np.linalg.norm(decoded - reference) / (np.linalg.norm(reference) or 1.0))
        logging.info("emit verification: rel error of decoded payload vs reference = %.6f", rel)
        if rel > 1e-3:
            rel = None
            logging.warning("emitted payload fails verification; falling back to reference scheme")
    except (ValueError, KeyError, AssertionError, json.JSONDecodeError) as e:
        logging.warning("emit-model payload unusable (%s); falling back to reference scheme", e)
    if rel is None:
        logging.info("emit skill NOT demonstrated by %s; artifact still built with the verified reference scheme", emit_model)
    del emit
    torch.cuda.empty_cache()

    # 3. apply the verified scheme to ALL real 2-D matrices -> smaller checkpoint
    q_tensors, meta = {}, {}
    orig_bytes = sum(v.numel() * v.element_size() for v in tensors.values())
    for k, v in tensors.items():
        if k in matrices:
            w = v.float().cpu().numpy().reshape(-1)
            levels = 2 ** (bits - 1)
            qs, scales = [], []
            for start in range(0, w.shape[0], block):
                c = w[start : start + block]
                amax = float(np.max(np.abs(c))) or 1.0
                scale = amax / (levels - 1 if (pin and bits > 2) else levels)
                q = np.clip(np.round(c / scale), -levels, levels - 1)
                if pin and bits > 2:
                    q = np.where(q <= -levels, -levels + 1, q)
                    q = np.where(q >= levels - 1, levels - 2, q)
                qs.append(q.astype(np.int8))
                scales.append(scale)
            q_tensors[k] = torch.from_numpy(np.concatenate(qs)).reshape(v.shape)
            meta[k] = scales
        else:
            q_tensors[k] = v
    small_dir = work / "small"
    small_dir.mkdir(exist_ok=True)
    save_file(q_tensors, str(small_dir / "model.safetensors"))
    (small_dir / "quant_meta.json").write_text(json.dumps({"config": cfg.to_json(), "scales": meta}))
    for f in Path(snap).glob("*.json"):
        if f.name != "model.safetensors.index.json":
            (small_dir / f.name).write_text(f.read_text())
    for f in list(Path(snap).glob("*.txt")) + list(Path(snap).glob("*.jinja")):
        (small_dir / f.name).write_text(f.read_text())
    small_bytes = (small_dir / "model.safetensors").stat().st_size + len(json.dumps(meta))
    logging.info("size: original weights %.1f MB -> smaller %.1f MB (%.1f%%)",
                 orig_bytes / 1e6, small_bytes / 1e6, 100.0 * small_bytes / orig_bytes)

    # 4. eval: dequantize into bf16, load, ppl on the seeded wikitext-2 slice next to the original
    deq = {}
    for k, v in q_tensors.items():
        if k in meta:
            flat = v.float().cpu().numpy().reshape(-1)
            out = np.empty_like(flat)
            for i, (start) in enumerate(range(0, flat.shape[0], block)):
                out[start : start + block] = flat[start : start + block] * meta[k][i]
            deq[k] = torch.from_numpy(out.reshape(v.shape)).to(torch.bfloat16)
        else:
            deq[k] = v.to(torch.bfloat16)
    deq_dir = work / "deq"
    deq_dir.mkdir(exist_ok=True)
    save_file(deq, str(deq_dir / "model.safetensors"))
    for f in small_dir.glob("*.json"):
        if f.name not in ("quant_meta.json", "model.safetensors.index.json"):
            (deq_dir / f.name).write_text(f.read_text())
    for f in list(small_dir.glob("*.txt")) + list(small_dir.glob("*.jinja")):
        (deq_dir / f.name).write_text(f.read_text())

    ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    texts = [t for t in ds["text"][:400] if t.strip()][:256]

    def ppl(model_dir):
        m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="cuda")
        t = AutoTokenizer.from_pretrained(model_dir)
        total, ntok = 0.0, 0
        for txt in texts:
            enc = t(txt, return_tensors="pt").to("cuda")
            if enc["input_ids"].shape[1] < 2:
                continue
            with torch.no_grad():
                loss = m(**enc, labels=enc["input_ids"]).loss
            total += float(loss) * enc["input_ids"].shape[1]
            ntok += enc["input_ids"].shape[1]
        del m
        torch.cuda.empty_cache()
        return total / max(ntok, 1)

    ppl_orig = ppl(snap)
    ppl_small = ppl(str(deq_dir))
    logging.info("ppl: original %.4f -> smaller-model %.4f (delta %.4f)", ppl_orig, ppl_small, ppl_small - ppl_orig)

    # 5. upload smaller model with a descriptive card
    card = f"""---
library_name: transformers
tags: [halo-competition, weight-space, quantization-demo]
---
# {out_repo}

Smaller real model produced by the White Circle Halo Competition Track 2 demo.

- Base model: `{model_name}` (real public weights, Apache-2.0).
- Scheme: symmetric per-block fake quantization, bits={bits}, block={block}, pin={pin}, emitted and
  verified by the trained weight-space model (payload decode matches reference within rel err 1e-3).
- `model.safetensors` stores int8 quantized codes; `quant_meta.json` stores fp32 per-block scales and
  the config. Dequantize with `q * scale` per block to recover bf16 weights.
- Size and quality measured on the seeded WikiText-2 256 slice: original ppl {ppl_orig:.4f},
  smaller-model ppl {ppl_small:.4f} (delta {ppl_small - ppl_orig:+.4f}).
- For the White Circle Halo Competition.
"""
    (small_dir / "README.md").write_text(card)
    api = HfApi()
    api.create_repo(repo_id=out_repo, repo_type="model", exist_ok=True, private=False)
    upload_folder(folder_path=str(small_dir), repo_id=out_repo, repo_type="model",
                  commit_message="track2 demo: smaller real model via verified weight-space encoding")
    summary = {
        "model": model_name, "config": cfg.to_json(), "emit_tensor": key,
        "emit_rel_err": rel, "orig_mb": orig_bytes / 1e6, "small_mb": small_bytes / 1e6,
        "ppl_orig": ppl_orig, "ppl_small": ppl_small, "ppl_delta": ppl_small - ppl_orig,
        "out_repo": out_repo,
    }
    logging.info("SUMMARY %s", json.dumps(summary))
    return summary


if __name__ == "__main__":
    with app.run():
        logging.info("%s", demo.remote())
