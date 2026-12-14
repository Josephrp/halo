"""Non-coding head-to-head QA eval using Halo's own exam_qa environment (MMLU):
serve a produced FULL model and its ancestor with vLLM, run
`scripts/environments/inference/eval_env.py --env_type exam_qa` on cais/mmlu
validation (300 examples, 0-shot, letter-graded), upload h2h_<label>_qa.json
to Tonic/halo-demo-v1.

Run inside a Daytona GPU sandbox (halo image) from /workspace:

  python -m competition.daytona_eval_qa --model Tonic/halo-ws-f-materialized-x \
      --base Qwen/Qwen3-4B-Instruct-2507 --label f-mat-x --n 300 --wait-minutes 60
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.request

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("eval-qa")

OUT_DATASET = "Tonic/halo-demo-v1"


def _hf():
    from huggingface_hub import HfApi, upload_file
    return HfApi(), upload_file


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
        time.sleep(60)


def serve(model: str, port: int) -> subprocess.Popen:
    srv = subprocess.Popen(
        [sys.executable, "-m", "vllm.entrypoints.openai.api_server", model,
         "--port", str(port), "--dtype", "bfloat16"],
        stdout=open(f"/tmp/vllm_{port}.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(180):
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            log.info("vllm up for %s on port %d", model, port)
            return srv
        except Exception:
            time.sleep(5)
    raise RuntimeError(f"vllm did not come up for {model} (see /tmp/vllm_{port}.log)")


def halo_exam_qa(model: str, port: int, n: int) -> dict:
    """Run Halo's exam_qa eval (MMLU validation) against the served model; parse the report."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    r = subprocess.run([
        "python", "scripts/environments/inference/eval_env.py",
        "--env_type", "exam_qa",
        "--dataset", "cais/mmlu@all", "--split", "validation",
        "--prompt_field", "question", "--context_fields", "choices", "--answer_field", "answer",
        "--base_url", f"http://localhost:{port}/v1", "--model", model,
        "--num_examples", str(n), "--num_samples", "1",
        "--max_tokens", "16", "--temperature", "0.0",
    ], capture_output=True, text=True, env=env, cwd="/workspace")
    log.info("exam_qa rc=%d tail: %s", r.returncode, (r.stdout or r.stderr)[-600:])
    out = (r.stdout or "") + (r.stderr or "")
    m = re.search(r"overall: n=(\d+)\s+mean_reward=([\d.]+)\s+success@1=([\d.]+)", out)
    if not m:
        raise RuntimeError(f"could not parse exam_qa report rc={r.returncode}: {out[-800:]}")
    return {"model": model, "eval": "halo exam_qa cais/mmlu@all validation",
            "n": int(m.group(1)), "accuracy": float(m.group(2)),
            "success_at_1": float(m.group(3)), "rc": r.returncode}


def main(a) -> dict:
    api, upload_file = _hf()
    wait_repo(api, a.model, a.wait_minutes)
    res = {"label": a.label, "eval": "halo exam_qa (MMLU validation, 0-shot, letter-graded)", "n_requested": a.n}
    srv = serve(a.model, 8000)
    try:
        res["produced"] = halo_exam_qa(a.model, 8000, a.n)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
    srv = serve(a.base, 8001)
    try:
        res["ancestor"] = halo_exam_qa(a.base, 8001, a.n)
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except Exception:
            srv.kill()
    res["delta_accuracy"] = res["produced"]["accuracy"] - res["ancestor"]["accuracy"]
    upload_file(path_or_fileobj=json.dumps(res, indent=1).encode(),
                path_in_repo=f"h2h_{a.label}_qa.json", repo_id=OUT_DATASET,
                repo_type="dataset",
                commit_message=f"h2h QA eval {a.label} vs ancestor (halo exam_qa / MMLU)")
    log.info("uploaded h2h_%s_qa.json: produced acc=%.3f ancestor acc=%.3f delta=%+.3f",
             a.label, res["produced"]["accuracy"], res["ancestor"]["accuracy"], res["delta_accuracy"])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--wait-minutes", type=int, default=60)
    a = ap.parse_args()
    print(json.dumps(main(a), indent=1)[:2000])
