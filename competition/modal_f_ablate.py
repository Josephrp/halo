"""Phase 0 of the F plan: ablations on the existing checkpoint-300 adapter, no training.

For each of the 24 held-out blocks (seed 9917, chunks reused from ab_f_final_emitted.jsonl):
  - baseline prompt, max_new_tokens 4096 (as in the A/B)
  - baseline prompt, max_new_tokens 8192 (truncation check)
  - scale-in-prompt (emit_prompt_with_scale), 4096
  - two-turn: ask for scales only, then codes with those scales, 4096 each
Every emission is scored with payload_match_rate (exact-code match) and payload_correct
(procedural corrector ceiling). Results -> Tonic/halo-ws-f-ab/ablate_<tag>.json.

Run from halo-private root:
  set -a; . ../scratchpad-ref/modal.env; set +a; export PYTHONIOENCODING=utf-8
  modal run competition/modal_f_ablate.py::ablate --tag r1
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import modal
from huggingface_hub import HfApi, hf_hub_download, upload_file

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_REPO = "Tonic/halo-ws-f-sft"
ADAPTER_SUB = "checkpoint-300"
BITS, BLOCK, PIN = 4, 64, True
OUT_DATASET = "Tonic/halo-ws-f-ab"

app = modal.App("halo-ws-f-ablate")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_TOKEN": __import__("os").environ.get("HF_TOKEN", "")})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


def _chunks() -> list[dict]:
    path = hf_hub_download(OUT_DATASET, "ab_f_final_emitted.jsonl", repo_type="dataset")
    seen, blocks = set(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["arm"] == "adapter" and row["block_id"] not in seen:
            seen.add(row["block_id"])
            blocks.append({"block_id": row["block_id"], "chunk": row["chunk"]})
    return blocks


@app.function(gpu="L4", image=image, timeout=21600)
def ablate(tag: str = "r1") -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from competition.ws_ab import (
        emit_prompt, emit_prompt_with_scale, parse_payload,
        payload_match_rate, payload_correct,
    )

    logging.basicConfig(level=logging.INFO)
    blocks = _chunks()
    logging.info("ablate on %d held-out blocks", len(blocks))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(model, ADAPTER_REPO, subfolder=ADAPTER_SUB)
    model.eval()

    def gen(prompt: str, max_new_tokens: int) -> str:
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    variants = {
        "baseline_4k": lambda b: (emit_prompt(b["chunk"], BITS, BLOCK, PIN), 4096),
        "baseline_8k": lambda b: (emit_prompt(b["chunk"], BITS, BLOCK, PIN), 8192),
        "with_scale": lambda b: (emit_prompt_with_scale(b["chunk"], BITS, BLOCK, PIN), 4096),
    }
    results = {v: [] for v in variants}
    results["two_turn"] = []
    for b in blocks:
        for name, fn in variants.items():
            prompt, mnt = fn(b)
            raw = gen(prompt, mnt)
            try:
                payload = parse_payload(raw)
            except Exception as e:
                payload = {"error": str(e)}
            results[name].append(_score(b, payload))
        # two-turn: first ask for the scales only, then emit codes with those scales fixed
        p1 = ("Compute the per-block quantization scales for the following 256 float32 values with "
              f"bits={BITS}, block={BLOCK}, pin={PIN}: scale_i = max(|block_i|)/7. Reply with ONLY a JSON "
              f"array of {256 // BLOCK} floats.\nVALUES:\n" + json.dumps(b["chunk"]))
        raw1 = gen(p1, 256)
        try:
            scales = json.loads(raw1[raw1.find("["): raw1.rfind("]") + 1])
            assert len(scales) == 256 // BLOCK
        except Exception:
            scales = None
        if scales is not None:
            p2 = (emit_prompt_with_scale(b["chunk"], BITS, BLOCK, PIN))
            raw2 = gen(p2, 4096)
        else:
            raw2 = raw1
        try:
            payload = parse_payload(raw2)
        except Exception as e:
            payload = {"error": str(e)}
        results["two_turn"].append(_score(b, payload))
        logging.info("block %s done", b["block_id"])

    summary = {name: _summarize(rows) for name, rows in results.items()}
    out = {"tag": tag, "adapter": f"{ADAPTER_REPO}:{ADAPTER_SUB}", "n_blocks": len(blocks),
           "summary": summary, "rows": {k: v for k, v in results.items()}}
    api = HfApi()
    upload_file(path_or_fileobj=json.dumps(out).encode(), path_in_repo=f"ablate_{tag}.json",
                repo_id=OUT_DATASET, repo_type="dataset",
                commit_message=f"F ablations {tag}: baseline/with-scale/two-turn + corrector")
    return summary


def _score(block: dict, payload: dict) -> dict:
    from competition.ws_ab import payload_match_rate, payload_correct
    chunk = block["chunk"]
    match = payload_match_rate(payload, chunk, BITS, BLOCK, PIN) if "blocks" in payload else 0.0
    corr = payload_correct(payload, chunk, BITS, BLOCK) if "blocks" in payload else {"rel_err": float("inf")}
    return {"block_id": block["block_id"], "match_rate": match,
            "corrected_rel_err": corr["rel_err"], "parsed": "blocks" in payload}


def _summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    parsed = sum(1 for r in rows if r["parsed"])
    return {
        "n": len(rows), "parsed": parsed,
        "mean_match_rate": sum(r["match_rate"] for r in rows) / n,
        "mean_corrected_rel_err": sum(r["corrected_rel_err"] for r in rows if r["corrected_rel_err"] != float("inf")) / max(1, sum(1 for r in rows if r["corrected_rel_err"] != float("inf"))),
        "corrected_pass_5pct": sum(1 for r in rows if r["corrected_rel_err"] <= 0.05) / n,
    }


if __name__ == "__main__":
    import sys
    print(ablate.remote(sys.argv[1] if len(sys.argv) > 1 else "r1"))
