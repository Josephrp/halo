"""Phase 1 of the F plan: generate the ws4 payload dataset (procedural labels, verified).

Freezes blocks from real weights of several models (seed 4242, disjoint from holdout 9917),
builds reference payloads for several (bits, block, pin) configs, keeps only rows whose
payload passes payload_decode semantics (rel <= 1e-3 vs the fake-quantized reference), and
uploads chat messages to Tonic/halo-ws-data-ws4 (train.jsonl) + a small holdout split.

Run from halo-private root:
  set -a; . ../scratchpad-ref/modal.env; set +a; export PYTHONIOENCODING=utf-8
  modal run competition/modal_f_data.py::gen --tag ws4
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import modal
from huggingface_hub import HfApi, upload_file

OUT_DATASET = "Tonic/halo-ws-data-ws4"
TRAIN_SEED = 4242  # disjoint from holdout seed 9917
HOLDOUT_SEED = 9917
BLOCKS_PER_MODEL = 1500
MODELS = ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B",
          "openai/gpt-oss-20b"]  # gpt-oss adds dense 2-D matrices + MXFP4-dequantized MoE experts
CONFIGS = [(4, 64, True), (4, 64, False), (8, 64, True), (4, 128, True),
           (4, 32, True), (8, 32, True)]  # block=32 rows match the MXFP4 group size

app = modal.App("halo-ws-f-data")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_TOKEN": __import__("os").environ.get("HF_TOKEN", "")})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


@app.function(gpu="L4", image=image, timeout=14400)
def gen(tag: str = "ws4", holdout_per_model: int = 100) -> dict:
    import numpy as np
    from competition.ws_ab import emit_prompt, freeze_blocks
    from competition import wsgen

    logging.basicConfig(level=logging.INFO)
    api = HfApi()
    train_rows, hold_rows = [], []
    for model_name in MODELS:
        blocks = freeze_blocks(model_name, BLOCKS_PER_MODEL, TRAIN_SEED)
        hold = freeze_blocks(model_name, holdout_per_model, HOLDOUT_SEED)
        for b in blocks + hold:
            import numpy as _np
            if not _np.all(_np.isfinite(b["chunk"])):
                continue  # skip non-finite blocks (e.g. sanitized e4m3 NaN scales)
            target = hold_rows if b in hold else train_rows
            for bits, block, pin in CONFIGS:
                qs, scales = wsgen.quantize_block_codes(np.asarray(b["chunk"], dtype=np.float32), bits, block, pin)
                payload = {"config": {"bits": bits, "block": block, "pin": pin},
                           "blocks": [{"scale": s, "q": q} for q, s in zip(qs, scales)]}
                fq = np.asarray(wsgen.fake_quantize_block(np.asarray(b["chunk"], dtype=np.float32), bits, block, pin)).reshape(-1)
                dec = np.array([q * s for q, s in zip([q for bl in payload["blocks"] for q in bl["q"]], np.repeat(scales, block))])
                num = float(np.sqrt(np.sum((dec - fq) ** 2)))
                den = float(np.sqrt(np.sum(fq ** 2))) or 1.0
                if num / den > 1e-3:
                    continue  # payload_decode guard: label must reproduce the reference exactly
                target.append({
                    "messages": [
                        {"role": "user", "content": emit_prompt(b["chunk"], bits, block, pin)},
                        {"role": "assistant", "content": json.dumps(payload)},
                    ],
                    "model": model_name, "block_id": b["block_id"], "seed": b["seed"],
                    "bits": bits, "block": block, "pin": pin,
                })
        logging.info("%s: %d train + %d hold rows so far", model_name, len(train_rows), len(hold_rows))

    def dump(rows):
        return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)

    def merged(existing_path: str, new_rows: list) -> list:
        """Accumulate: download the split if a previous run uploaded it, dedup by content key."""
        seen, out = set(), []
        try:
            from huggingface_hub import hf_hub_download
            local = hf_hub_download(OUT_DATASET, existing_path, repo_type="dataset")
            with open(local, encoding="utf-8") as fh:
                old = [json.loads(l) for l in fh if l.strip()]
        except Exception:
            old = []
        for r in old + new_rows:
            key = (r["model"], r["block_id"], r["seed"], r["bits"], r["block"], r["pin"])
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out

    train_rows = merged("train.jsonl", train_rows)
    hold_rows = merged("holdout.jsonl", hold_rows)
    upload_file(path_or_fileobj=dump(train_rows).encode(), path_in_repo="train.jsonl",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message=f"ws4 train rows ({tag}, {len(train_rows)} total)")
    upload_file(path_or_fileobj=dump(hold_rows).encode(), path_in_repo="holdout.jsonl",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message=f"ws4 holdout rows ({tag}, {len(hold_rows)} total)")
    card = (
        "---\nlicense: apache-2.0\ntags: [halo-competition, whitecircle-halo-competition, weightspace]\n"
        "---\n\n# halo-ws-data-ws4\n\nProcedurally generated quantized-weight payload dataset for the "
        "White Circle Halo Competition (track ft-hf, F model). Blocks are real float32 slices of "
        "Qwen3-4B/1.8B/0.6B and openai/gpt-oss-20b weights (dense 2-D matrices plus MXFP4-dequantized MoE experts; train seed 4242, holdout seed 9917, disjoint); labels are the "
        "deterministic reference quantizer's payloads (wsgen.quantize_block_codes), kept only when "
        "they pass payload_decode (rel <= 1e-3 vs the fake-quantized reference). No third-party data.\n"
        "Team lead: @Josephrp.\n"
    )
    upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message="ws4 dataset card")
    return {"train": len(train_rows), "holdout": len(hold_rows)}


if __name__ == "__main__":
    import sys
    print(gen.remote(sys.argv[1] if len(sys.argv) > 1 else "ws4"))
