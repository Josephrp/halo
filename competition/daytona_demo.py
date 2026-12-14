"""Demo: the two produced models working together.

W (Tonic/halo-kernel-w-sft-fast) writes CUDA kernels for held-out problems; the procedural
KernelEnvironment verifier grades correctness + geometric speedup.
F (Tonic/halo-ws-f-sft-v2) emits 4-bit payloads for sampled weight blocks of FOUR target
models (qwen3-4b, gpt-oss-20b, ministral-8b, gemma-4-26b-a4b); we measure rel err and
compressed size per model.

Run inside a Daytona GPU sandbox (halo image) from /workspace:

  python -m competition.daytona_demo --out Tonic/halo-demo-v1

Uploads demo.json + per-target rows + README card to the out dataset repo (public).
HF_TOKEN must be in env. Gated/failed targets are skipped with a note, never fatal.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("demo")

F_ADAPTER = "Tonic/halo-ws-f-sft-v2"
F_SUBFOLDER = "checkpoint-1012"
W_ADAPTER = "Tonic/halo-kernel-w-sft-fast"
W_SUBFOLDER = "checkpoint-596"
POLICY = "Qwen/Qwen3-4B-Instruct-2507"
BITS, BLOCK, PIN = 4, 64, True

TARGETS = [
    ("qwen", "Qwen/Qwen3-4B-Instruct-2507"),
    ("gpt-oss", "openai/gpt-oss-20b"),
    ("mistral", "mistralai/Ministral-3-8B-Instruct-2512-BF16"),
    ("gemma4", "google/gemma-4-26B-A4B-it"),
]

KERNEL_CASES = 4  # holdout cases graded through the procedural verifier


def _hf():
    from huggingface_hub import HfApi, upload_file
    return HfApi(), upload_file


def gen_fn(model, tok):
    def gen(prompt: str, max_new_tokens: int) -> str:
        import torch
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen


def load_policy():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(POLICY)
    model = AutoModelForCausalLM.from_pretrained(POLICY, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    return model, tok


def demo_weights(gen) -> list[dict]:
    """F emits payloads for sampled blocks of each target model."""
    from competition.ws_ab import freeze_blocks, emit_prompt_with_scale, parse_payload, payload_rel_err, payload_bytes, checkpoint_bytes
    rows = []
    for name, repo in TARGETS:
        try:
            blocks = freeze_blocks(repo, n_blocks=6, seed=64122, chunk=256)
        except Exception as e:
            log.warning("freeze_blocks %s failed: %s", repo, e)
            rows.append({"target": name, "repo": repo, "error": str(e)[:200], "blocks": []})
            continue
        trows = []
        for b in blocks:
            try:
                prompt = emit_prompt_with_scale(b["chunk"], BITS, BLOCK, PIN)
                text = gen(prompt, 4096)
                payload = parse_payload(text)
                rel = payload_rel_err(payload, b["chunk"], BITS)
                trows.append({"block_id": b["block_id"], "rel_err": rel,
                              "payload_bytes": payload_bytes(payload),
                              "chunk_bytes": checkpoint_bytes(len(b["chunk"]), BITS)})
            except Exception as e:
                trows.append({"block_id": b["block_id"], "error": str(e)[:120]})
        rels = [r["rel_err"] for r in trows if "rel_err" in r]
        rows.append({"target": name, "repo": repo, "n_blocks": len(blocks),
                     "mean_rel_err": sum(rels) / max(1, len(rels)),
                     "pass_5pct": sum(1 for r in rels if r <= 0.05) / max(1, len(rels)),
                     "blocks": trows})
        log.info("weights %s (%s): %d blocks, mean rel_err %.4f", name, repo, len(blocks),
                 rows[-1]["mean_rel_err"])
    return rows


def demo_kernels(gen) -> dict:
    """W writes kernels for holdout cases; procedural verifier grades pass + speedup."""
    import os
    from halo.environments.registry import register_environment
    try:
        from halo.environments.tasks.coding.kernels import KernelEnvironment
    except ImportError:
        from competition.kernel_env_bundle import KernelEnvironment
    register_environment("kernel", lambda config: KernelEnvironment(**config), override=True)
    from huggingface_hub import hf_hub_download, snapshot_download
    snapshot_download("Tonic/halo-kernel-probs-18", repo_type="dataset", local_dir="/tmp/halo-kernels18")
    hp = hf_hub_download("Tonic/halo-kernel-probs-18", "holdout.jsonl", repo_type="dataset")
    rows = [json.loads(l) for l in Path(hp).read_text(encoding="utf-8").splitlines() if l.strip()]
    cases = rows[:KERNEL_CASES]
    env = KernelEnvironment(cases_root="/tmp/halo-kernels18", sandbox_backend="local", grade_memory_mb=32768)
    out = []
    for r in cases:
        comp = gen(r["prompt"], 1024)
        eid, _ = env.reset([r["prompt"]], [{"case": r["case"]}])
        step = env.step(eid, [comp])[0]
        info = step.trajectory.info
        out.append({"case": r["case"], "all_pass": info.get("kernel_all_pass"),
                    "geom_speedup": info.get("kernel_speedup"), "error": info.get("kernel_error")})
    passed = [r for r in out if r["all_pass"]]
    return {"n": len(out), "pass_at_1": len(passed) / max(1, len(out)),
            "mean_speedup_passed": (sum(r["geom_speedup"] for r in passed) / len(passed)) if passed else None,
            "cases": out}


def main(out_repo: str) -> dict:
    from peft import PeftModel
    model, tok = load_policy()
    gen = gen_fn(model, tok)

    # F with adapter loaded
    fmodel = PeftModel.from_pretrained(model, F_ADAPTER, subfolder=F_SUBFOLDER)
    fmodel.eval()
    fgen = gen_fn(fmodel, tok)
    weight_rows = demo_weights(fgen)
    del fmodel

    # W with adapter loaded
    wmodel = PeftModel.from_pretrained(model, W_ADAPTER, subfolder=W_SUBFOLDER)
    wmodel.eval()
    wgen = gen_fn(wmodel, tok)
    kernel_res = demo_kernels(wgen)

    demo = {
        "demo": "W kernel-writer + F weight-bit-writer, produced with Halo, track ft-hf",
        "policy_base": POLICY,
        "w_adapter": f"{W_ADAPTER}/{W_SUBFOLDER}",
        "f_adapter": f"{F_ADAPTER}/{F_SUBFOLDER}",
        "kernels": kernel_res,
        "weights": weight_rows,
        "config": {"bits": BITS, "block": BLOCK, "pin": PIN, "chunk_values": 256},
    }
    api, upload_file = _hf()
    api.create_repo(out_repo, exist_ok=True, private=False, repo_type="dataset")
    upload_file(path_or_fileobj=json.dumps(demo, indent=1).encode(), path_in_repo="demo.json",
                repo_id=out_repo, repo_type="dataset", commit_message="demo v1: W kernels + F weight payloads for qwen/gpt-oss/mistral/gemma4")
    readme = f"""---
tags: [halo-competition, whitecircle-halo-competition, demo]
---

# halo-demo-v1

Demo artifacts produced for the **White Circle Halo Competition** (track `ft-hf`,
model {POLICY}, cutoff Dec 10, 2026). Team lead: @Josephrp.

`demo.json` shows the two post-trained models working together on Daytona (RTX 4090):
- **W** (`{W_ADAPTER}` @ `{W_SUBFOLDER}`) writes CUDA kernels for held-out problems; the
  procedural KernelEnvironment verifier grades pass@1 and geometric speedup.
- **F** (`{F_ADAPTER}` @ `{F_SUBFOLDER}`) emits 4-bit quantized payloads for sampled
  256-value weight blocks of four target models: Qwen3-4B, GPT-OSS-20B, Ministral-3-8B,
  Gemma-4-26B-A4B — rel err and compressed size per block.
"""
    upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md",
                repo_id=out_repo, repo_type="dataset", commit_message="demo card")
    log.info("uploaded demo to %s", out_repo)
    return demo


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Tonic/halo-demo-v1")
    a = ap.parse_args()
    print(json.dumps(main(a.out), indent=1)[:2000])
