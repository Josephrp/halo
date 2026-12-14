"""Eval one produced (base, W-adapter, F-adapter) triple head-to-head vs the ancestor base.

  python -m competition.daytona_eval_all --name luciole1b \
      --base OpenLLM-France/Luciole-1B-Instruct-1.1 \
      --w-adapter Tonic/halo-kernel-w-sft-luciole1b \
      --f-adapter Tonic/halo-ws-f-sft-luciole1b --wait-minutes 480

W arm: generate kernels for the 24-case holdout with base and with W-adapter, grade both
with the procedural KernelEnvironment (pass@1 accuracy + geometric speedup).
F arm: emit 4-bit payloads for 24 sampled blocks of THIS base model with the base itself and
with the F-adapter; report mean rel err for both.
Uploads eval_<name>.json to Tonic/halo-demo-v1. Big models load 4-bit.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("evalall")

OUT_DATASET = "Tonic/halo-demo-v1"
HOLDOUT = "Tonic/halo-kernel-probs-18"
N_CASES = 24
N_BLOCKS = 24
BITS, BLOCK, PIN = 4, 64, True


def _hf():
    from huggingface_hub import HfApi, upload_file, hf_hub_download, snapshot_download
    return HfApi(), upload_file, hf_hub_download, snapshot_download


def wait_adapter(api, repo: str, wait_minutes: int):
    deadline = time.time() + wait_minutes * 60
    while True:
        try:
            files = api.list_repo_files(repo)
            if any(f.endswith("adapter_model.safetensors") or f.endswith("adapter_model.bin") for f in files):
                log.info("adapter %s is up", repo)
                return
        except Exception:
            pass
        if time.time() > deadline:
            raise RuntimeError(f"{repo} never appeared")
        log.info("waiting for %s ...", repo)
        time.sleep(60)


def load_base(base: str, adapter: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    big = any(k in base.lower() for k in ("gpt-oss", "gemma-4"))
    kw = dict(torch_dtype=torch.bfloat16, device_map="auto")
    if big:
        kw.update(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained(base)
    m = AutoModelForCausalLM.from_pretrained(base, **kw)
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    return m, tok


def gen_fn(m, tok):
    def gen(prompt: str, max_new_tokens: int) -> str:
        import torch
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(m.device)
        with torch.no_grad():
            out = m.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return gen


def eval_w(base: str, w_adapter: str | None) -> dict:
    from halo.environments.registry import register_environment
    try:
        from halo.environments.tasks.coding.kernels import KernelEnvironment
    except ImportError:
        from competition.kernel_env_bundle import KernelEnvironment
    register_environment("kernel", lambda config: KernelEnvironment(**config), override=True)
    api, _, hf_hub_download, snapshot_download = _hf()
    snapshot_download(HOLDOUT, repo_type="dataset", local_dir="/tmp/halo-kernels18")
    hp = hf_hub_download(HOLDOUT, "holdout.jsonl", repo_type="dataset")
    cases = [json.loads(l) for l in Path(hp).read_text(encoding="utf-8").splitlines() if l.strip()][:N_CASES]
    m, tok = load_base(base, w_adapter)
    gen = gen_fn(m, tok)
    env = KernelEnvironment(cases_root="/tmp/halo-kernels18", sandbox_backend="local", grade_memory_mb=16384)
    out = []
    for r in cases:
        comp = gen(r["prompt"], 1024)
        eid, _ = env.reset([r["prompt"]], [{"case": r["case"]}])
        step = env.step(eid, [comp])[0]
        info = step.trajectory.info
        out.append({"case": r["case"], "all_pass": bool(info.get("kernel_all_pass")),
                    "geom_speedup": info.get("kernel_speedup"), "error": info.get("kernel_error")})
    del m
    passed = [r for r in out if r["all_pass"]]
    return {"n": len(out), "pass_at_1": len(passed) / max(1, len(out)),
            "mean_speedup_passed": (sum(r["geom_speedup"] for r in passed) / len(passed)) if passed else None,
            "cases": out}


def eval_f(base: str, f_adapter: str | None) -> dict:
    from competition.ws_ab import freeze_blocks, emit_prompt_with_scale, parse_payload, payload_rel_err
    m, tok = load_base(base, f_adapter)
    gen = gen_fn(m, tok)
    blocks = freeze_blocks(base, n_blocks=N_BLOCKS, seed=64122, chunk=256)
    rels = []
    for b in blocks:
        try:
            prompt = emit_prompt_with_scale(b["chunk"], BITS, BLOCK, PIN)
            payload = parse_payload(gen(prompt, 4096))
            rels.append(payload_rel_err(payload, b["chunk"], BITS))
        except Exception as e:
            rels.append(float("inf"))
    fin = [r for r in rels if r != float("inf")]
    return {"n_blocks": len(blocks), "mean_rel_err": sum(fin) / max(1, len(fin)),
            "pass_5pct": sum(1 for r in fin if r <= 0.05) / max(1, len(fin))}


def main(name: str, base: str, w_adapter: str, f_adapter: str, wait_minutes: int) -> dict:
    api, upload_file, _, _ = _hf()
    wait_adapter(api, w_adapter, wait_minutes)
    wait_adapter(api, f_adapter, wait_minutes)
    res = {"name": name, "base": base,
           "w": {"ancestor": eval_w(base, None), "produced": eval_w(base, w_adapter)},
           "f": {"ancestor": eval_f(base, None), "produced": eval_f(base, f_adapter)}}
    upload_file(path_or_fileobj=json.dumps(res, indent=1).encode(),
                path_in_repo=f"eval_{name}.json", repo_id=OUT_DATASET, repo_type="dataset",
                commit_message=f"eval {name}: W+F vs ancestor base")
    log.info("uploaded eval_%s.json", name)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--w-adapter", required=True)
    ap.add_argument("--f-adapter", required=True)
    ap.add_argument("--wait-minutes", type=int, default=480)
    a = ap.parse_args()
    print(json.dumps(main(a.name, a.base, a.w_adapter, a.f_adapter, a.wait_minutes), indent=1)[:2000])
