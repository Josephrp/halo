"""Head-to-head eval of a produced FULL model vs its ancestor (base) model.

Run inside a Daytona GPU sandbox (halo image) from /workspace:

  python -m competition.daytona_eval_h2h --model Tonic/halo-kernel-w-sft-fast-merged \
      --label w-fast-merged --wait-minutes 360

Waits for the model repo to appear, serves it with vLLM, scores it on the 24-case
kernel holdout (procedural verifier: pass@1 accuracy + geometric speedup) and computes
chunked perplexity on a fixed text slice, then does the same for the ancestor base model
and uploads h2h_<label>.json (both arms) to Tonic/halo-demo-v1.
"""

from __future__ import annotations

import json, sys
import logging
import math
import os
import subprocess
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("h2h")

BASE = "Qwen/Qwen3-4B-Instruct-2507"
OUT_DATASET = "Tonic/halo-demo-v1"
HOLDOUT = "Tonic/halo-kernel-probs-18"
N_CASES = 24


def _hf():
    from huggingface_hub import HfApi, upload_file, hf_hub_download, snapshot_download
    return HfApi(), upload_file, hf_hub_download, snapshot_download


def wait_repo(api, repo: str, wait_minutes: int):
    deadline = time.time() + wait_minutes * 60
    while True:
        try:
            api.model_info(repo)
            log.info("model %s is up", repo)
            return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError(f"{repo} never appeared")
        log.info("waiting for %s ...", repo)
        time.sleep(60)


def serve_and_eval(model: str) -> dict:
    """Serve model with vLLM, run the kernel holdout eval + chunked ppl. Returns metrics."""
    api, _, hf_hub_download, snapshot_download = _hf()
    snapshot_download(HOLDOUT, repo_type="dataset", local_dir="/tmp/halo-kernels18")
    hp = hf_hub_download(HOLDOUT, "holdout.jsonl", repo_type="dataset")
    rows = [json.loads(l) for l in Path(hp).read_text(encoding="utf-8").splitlines() if l.strip()][:N_CASES]

    srv = subprocess.Popen([sys.executable, "-m", "vllm.entrypoints.openai.api_server", model, "--port", "8000", "--dtype", "bfloat16"],
                           stdout=open("/tmp/vllm.log", "w"), stderr=subprocess.STDOUT)
    try:
        import urllib.request
        for _ in range(120):
            try:
                urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
                break
            except Exception:
                time.sleep(5)
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        r = subprocess.run([
            "python", "-m", "competition.eval_kernel",
            "--env_type", "kernel",
            "--dataset", "/tmp/halo-kernels18/holdout.jsonl", "--split", "holdout",
            "--prompt_field", "prompt", "--context_fields", "case",
            "--base_url", "http://localhost:8000/v1", "--model", model,
            "--num_examples", str(N_CASES), "--num_samples", "1",
            "--max_tokens", "1024", "--temperature", "0.0",
            "--env_kwargs", json.dumps({"cases_root": "/tmp/halo-kernels18",
                                         "sandbox_backend": "local", "grade_memory_mb": 32768}),
        ], capture_output=True, text=True, env=env)
        log.info("eval_kernel rc=%d tail: %s", r.returncode, (r.stdout or r.stderr)[-500:])
        metrics = {"model": model, "eval_rc": r.returncode, "eval_tail": (r.stdout or "")[-2000:]}
        try:
            import re
            m = re.findall(r"pass@1[^\n]*", r.stdout or "")
            metrics["pass_at_1_lines"] = m
        except Exception:
            pass
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
    return metrics


def ppl_arm(model: str) -> dict:
    """Chunked perplexity of model on a fixed text slice (accuracy proxy for F-style models)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="auto")
    m.eval()
    text = "The transformer architecture relies on self-attention mechanisms. " * 300
    ids = tok(text, return_tensors="pt")["input_ids"][0].tolist()
    n, chunk, losses, weights = len(ids), 512, [], []
    with torch.no_grad():
        for s in range(0, n - 1, chunk):
            seg = ids[s: min(s + chunk + 1, n)]
            inp = torch.tensor([seg], device=m.device)
            logits = m(input_ids=inp).logits[0, :-1]
            tgt = inp[0, 1:]
            losses.append(float(torch.nn.functional.cross_entropy(logits.float(), tgt)) * len(tgt))
            weights.append(len(tgt))
    del m
    torch.cuda.empty_cache()
    return {"model": model, "ppl": math.exp(sum(losses) / max(1, sum(weights)))}


def main(model: str, label: str, wait_minutes: int):
    api, upload_file, _, _ = _hf()
    wait_repo(api, model, wait_minutes)
    kernel = serve_and_eval(model)
    ppl = ppl_arm(model)
    base_ppl = ppl_arm(BASE)
    res = {"label": label, "produced": {**kernel, **ppl}, "ancestor_base_ppl": base_ppl,
           "ppl_ratio_produced_over_base": ppl["ppl"] / base_ppl["ppl"]}
    upload_file(path_or_fileobj=json.dumps(res, indent=1).encode(),
                path_in_repo=f"h2h_{label}.json", repo_id=OUT_DATASET, repo_type="dataset",
                commit_message=f"h2h {label}: produced vs ancestor")
    log.info("uploaded h2h_%s.json", label)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--wait-minutes", type=int, default=360)
    a = ap.parse_args()
    print(json.dumps(main(a.model, a.label, a.wait_minutes), indent=1)[:2000])
