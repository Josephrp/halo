"""A/B kernel eval on one Modal L4: base model vs LoRA adapter, scored on correctness AND speed.

For each arm (base, adapter) and each holdout case: generate one kernel greedily, verify with
the procedural kernel_compile_run verifier (compile + all tests allclose + geom_speedup vs the
reference). Reports pass@1 (correctness) and mean geom_speedup (speed), overall and split by
whether the case's family appears in the speed-filtered training data (train_fast.jsonl).

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONIOENCODING=utf-8
  modal run competition/modal_ab_eval.py::ab_eval --adapter-repo Tonic/halo-kernel-sft-r1 --tag r1
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any

import modal
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
PENDING_REPO = "Tonic/halo-kernel-mt-pending"
DATA_REPO = "Tonic/halo-kernel-mt-data"
DEFAULT_SEEDS = [64122, 90417, 11893, 20481, 31773, 55077]

app = modal.App("halo-kernel-ab-eval")
image = (
    modal.Image.from_registry("cr.hf.co/tonic/halo-grpo:v12")  # halo image with pinned trl; local halo/ shadows the installed package
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


def family_of(case: str) -> str:
    return case.rsplit("_train", 1)[0].rsplit("_holdout", 1)[0]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure aggregation: per arm per slice -> n, pass_at_1, mean speedup (all / passed-only)."""
    out: dict[str, Any] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        groups.setdefault((r["arm"], r["slice"]), []).append(r)
    for (arm, slice_), rows in sorted(groups.items()):
        speeds = [float(r["geom_speedup"]) for r in rows if r.get("geom_speedup") is not None]
        passed_speeds = [float(r["geom_speedup"]) for r in rows if r.get("passed") and r.get("geom_speedup") is not None]
        n_pass = sum(1 for r in rows if r.get("passed"))
        out[f"{arm}/{slice_}"] = {
            "n": len(rows),
            "pass_at_1": n_pass / len(rows) if rows else 0.0,
            "n_pass": n_pass,
            "mean_speedup": sum(speeds) / len(speeds) if speeds else None,
            "mean_speedup_passed": sum(passed_speeds) / len(passed_speeds) if passed_speeds else None,
        }
    return out


def build_eval_rows(seed_dirs: dict[int, Path], n_holdout: int, speed_families: set[str]) -> list[dict[str, Any]]:
    """Holdout rows per seed with slice labels: all / speed_fam / nonspeed_fam."""
    rows: list[dict[str, Any]] = []
    for seed, sdir in sorted(seed_dirs.items()):
        holdout = sdir / "holdout.jsonl"
        if not holdout.exists():
            continue
        entries = [json.loads(l) for l in holdout.read_text(encoding="utf-8").splitlines() if l.strip()]
        random.Random(seed).shuffle(entries)
        for e in entries[:n_holdout]:
            fam = family_of(e["case"])
            rows.append({
                "seed": seed, "case": e["case"], "prompt": e["prompt"], "family": fam,
                "case_dir": str(sdir / e["case"]),
                "in_speed_data": fam in speed_families,
            })
    return rows


@app.function(
    gpu="L4",
    image=image,
    secrets=[modal.Secret.from_name("halo-hf")],
    timeout=14400,
)
def ab_eval(
    adapter_repo: str = "Tonic/halo-kernel-sft-r1",
    adapter_subfolder: str = "checkpoint-10",
    seeds: str = "",
    n_holdout: int = 4,
    max_new_tokens: int = 1024,
    tag: str = "r1",
) -> dict[str, Any]:
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace")
    from competition.verifiers import get
    from halo.environments.sandbox.factory import build_sandbox
    from halo.environments.tasks.coding.kernels import SYSTEM_PROMPT, extract_kernel_source

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_list = [int(s) for s in seeds.split(",") if s.strip()] if seeds else DEFAULT_SEEDS
    seeds = seed_list

    # --- per-seed case dirs: download from the pending repo, else regenerate with kernelgen2 ---
    import subprocess

    from competition.modal_gen import N_TRAIN, SEED_NFAMILIES, SEED_NTRAIN, SEED_SHAPE
    seed_dirs: dict[int, Path] = {}
    for s in seeds:
        target = Path(f"/workspace/competition/data/kernels-mt-{s}")
        try:
            csnap = snapshot_download(PENDING_REPO, repo_type="dataset", allow_patterns=f"cases-{s}/**")
            src = Path(csnap) / f"cases-{s}"
            if not (src / "holdout.jsonl").exists():
                raise FileNotFoundError(f"cases-{s}/holdout.jsonl")
            import shutil
            shutil.copytree(src, target, dirs_exist_ok=True)
        except Exception as e:
            logging.warning("case download for seed %s failed: %s; regenerating with kernelgen2", s, e)
            subprocess.run(
                ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", str(target),
                 "--device", "cuda", "--train", str(SEED_NTRAIN.get(s, N_TRAIN)), "--holdout", "8",
                 "--seed", str(s), "--holdout-families", "2",
                 "--n-families", str(SEED_NFAMILIES.get(s, 0)), "--shape-scale", str(SEED_SHAPE.get(s, 1))],
                cwd="/workspace", check=True,
            )
        seed_dirs[s] = target
    logging.info("seed case dirs: %s", sorted(seed_dirs))

    # --- speed-filtered training families ---
    fast_path = hf_hub_download(DATA_REPO, "train_fast.jsonl", repo_type="dataset")
    fast_cases = [json.loads(l)["case"] for l in Path(fast_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    speed_families = {family_of(c) for c in fast_cases}
    logging.info("speed families (%d): %s", len(speed_families), sorted(speed_families))

    rows = build_eval_rows(seed_dirs, n_holdout, speed_families)
    logging.info("eval rows: %d", len(rows))

    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verifier = get("kernel_compile_run")

    tok = AutoTokenizer.from_pretrained(MODEL)
    records: list[dict[str, Any]] = []

    for arm, adapter in (("base", None), ("adapter", adapter_repo)):
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter, subfolder=adapter_subfolder or None)
        model.eval()
        for i, row in enumerate(rows):
            msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["prompt"]}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            source = extract_kernel_source(gen)
            try:
                vr = verifier({"source": source}, {"sandbox": sandbox, "case_dir": row["case_dir"]})
                passed, details = vr.passed, vr.details
            except Exception as e:
                passed, details = False, {"error": f"{type(e).__name__}: {e}"}
            geom = details.get("geom_speedup") if isinstance(details, dict) else None
            slices = ["all", "speed_fam" if row["in_speed_data"] else "nonspeed_fam"]
            for sl in slices:
                records.append({"arm": arm, "slice": sl, "seed": row["seed"], "case": row["case"],
                                "family": row["family"], "passed": bool(passed), "geom_speedup": geom})
            logging.info("[%s] %d/%d %s passed=%s geom=%s", arm, i + 1, len(rows), row["case"], passed,
                         f"{geom:.3f}" if isinstance(geom, (int, float)) else geom)
        del model
        torch.cuda.empty_cache()

    summary = summarize(records)
    result = {"tag": tag, "adapter_repo": adapter_repo, "model": MODEL, "n_holdout_per_seed": n_holdout,
              "seeds": seeds, "speed_families": sorted(speed_families), "summary": summary, "records": records}
    api = HfApi()
    api.upload_file(
        path_or_fileobj=json.dumps(result, indent=2).encode("utf-8"),
        path_in_repo=f"ab-eval-{tag}.json",
        repo_id=DATA_REPO, repo_type="dataset",
        commit_message=f"ab eval {tag}: base vs {adapter_repo}",
    )
    logging.info("SUMMARY %s", json.dumps(summary, indent=2))
    logging.info("uploaded ab-eval-%s.json to %s", tag, DATA_REPO)
    return summary
