"""Track 1 W-model SFT on Modal L4: all 12,463 verified multi-turn trajectories.

Downloads train.jsonl from Tonic/halo-kernel-mt-data, rebuilds per-case prompts (case dirs
from the pending repo, kernelgen2 fallback), flattens each trajectory to multi-turn messages,
runs Halo SFT (LoRA on Qwen3-4B) with periodic checkpoint upload to HF and trackio logging.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONIOENCODING=utf-8
  modal run competition/modal_w_sft.py::train_w_sft
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal
from huggingface_hub import HfApi, hf_hub_download, snapshot_download, upload_folder

DATA_REPO = "Tonic/halo-kernel-mt-data"
PENDING_REPO = "Tonic/halo-kernel-mt-pending"
OUT_REPO = "Tonic/halo-kernel-w-sft"
TRACKIO_SPACE = "Tonic/halo-trackio"
FIX_SUFFIX = "\n\nPrevious attempt failed: "

app = modal.App("halo-kernel-w-sft")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("examples", "/workspace/examples")
    .add_local_dir("scripts", "/workspace/scripts")
)


def flatten_trajectories(trajs: list[dict], case_prompts: dict[str, str]) -> list[dict]:
    """Pure: multi-turn trajectories -> messages rows. Later turns get the failure feedback suffix."""
    rows = []
    for t in trajs:
        prompt = case_prompts.get(t["case"])
        if prompt is None:
            continue
        messages = []
        for i, turn in enumerate(t.get("turns") or []):
            user = prompt if i == 0 else prompt + FIX_SUFFIX + json.dumps((t["turns"][i - 1]).get("details", {}))
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": f"```python\n{turn['source']}\n```"})
        if messages:
            rows.append({"messages": messages})
    return rows


def _trainer_python() -> str:
    """Pick an interpreter with working torch+trl+trackio (sglang venv's triton builds fine;
    /usr/bin/python3 in the sglang base fails triton's gcc JIT)."""
    for cand in ("python", "/usr/bin/python3"):
        if subprocess.run([cand, "-c", "import torch, transformers"], capture_output=True).returncode == 0:
            subprocess.run([cand, "-m", "pip", "install", "--quiet", "trl==1.14.2", "trackio", "wandb", "clearml"],
                           capture_output=True)
            if subprocess.run([cand, "-c", "import trl, trackio, wandb, clearml"], capture_output=True).returncode == 0:
                return cand
    raise RuntimeError("no working trainer python found")


def _watch_checkpoints(out_dir: str, upload_repo: str, stop: threading.Event) -> None:
    """Upload each new checkpoint-* dir as it appears (preemption loses at most one interval)."""
    api = HfApi()
    seen: set[str] = set()
    while not stop.is_set():
        try:
            for d in sorted(Path(out_dir).glob("checkpoint-*")):
                if d.name in seen or not any(d.iterdir()):
                    continue
                api.upload_folder(folder_path=str(d), path_in_repo=d.name, repo_id=upload_repo,
                                  repo_type="model", commit_message=f"checkpoint {d.name}")
                seen.add(d.name)
                logging.info("uploaded %s to %s", d.name, upload_repo)
        except Exception as e:
            logging.warning("checkpoint upload failed: %s", e)
        stop.wait(60)


@app.function(
    gpu="L4",
    image=image,
    secrets=[modal.Secret.from_name("halo-hf")],
    timeout=21600,
)
def train_w_sft(
    upload_repo: str = OUT_REPO,
    data_file: str = "train.jsonl",
    epochs: float = 2.0,
    save_steps: int = 100,
    learning_rate: float = 1.0e-4,
    tag: str = "mt12k",
) -> str:
    import yaml

    sys.path.insert(0, "/workspace")
    from competition.modal_gen import N_TRAIN, PROC_SEEDS, SEEDS, SEED_NFAMILIES, SEED_NTRAIN, SEED_SHAPE

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # --- data ---
    data_path = hf_hub_download(DATA_REPO, data_file, repo_type="dataset")
    trajs = [json.loads(l) for l in Path(data_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    logging.info("loaded %d trajectories from %s/%s", len(trajs), DATA_REPO, data_file)

    # --- per-case prompts (download case dirs, kernelgen2 fallback) ---
    case_prompts: dict[str, str] = {}
    for s in SEEDS + PROC_SEEDS:
        target = Path(f"/workspace/competition/data/kernels-mt-{s}")
        try:
            csnap = snapshot_download(PENDING_REPO, repo_type="dataset", allow_patterns=f"cases-{s}/**")
            src = Path(csnap) / f"cases-{s}"
            if not (src / "holdout.jsonl").exists():
                raise FileNotFoundError(f"cases-{s}/holdout.jsonl")
            import shutil
            shutil.copytree(src, target, dirs_exist_ok=True)
        except Exception as e:
            logging.warning("case download for seed %s failed (%s); regenerating", s, e)
            subprocess.run(
                ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", str(target),
                 "--device", "cuda", "--train", str(SEED_NTRAIN.get(s, N_TRAIN)), "--holdout", "8",
                 "--seed", str(s), "--holdout-families", "2",
                 "--n-families", str(SEED_NFAMILIES.get(s, 0)), "--shape-scale", str(SEED_SHAPE.get(s, 1))],
                cwd="/workspace", check=True,
            )
        for split in ("train.jsonl", "holdout.jsonl"):
            f = target / split
            if f.exists():
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        r = json.loads(line)
                        case_prompts[r["case"]] = r["prompt"]
    logging.info("case prompts: %d", len(case_prompts))

    rows = flatten_trajectories(trajs, case_prompts)
    msg_path = Path(f"/tmp/w-sft-messages-{tag}.jsonl")
    with msg_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    logging.info("wrote %d message rows -> %s", len(rows), msg_path)

    # --- recipe ---
    recipe = yaml.safe_load(Path("/workspace/examples/sft/kernel/qwen3-4b-kernel-sft.yaml").read_text())
    recipe["dataset"] = [str(msg_path)]
    recipe["num_train_epochs"] = epochs
    recipe["learning_rate"] = learning_rate
    recipe["save_steps"] = save_steps
    recipe["max_length"] = 4096
    recipe["output_dir"] = f"/tmp/halo-kernel-w-sft-{tag}"
    recipe["report_to"] = ["trackio"]
    recipe["trackio_space_id"] = TRACKIO_SPACE
    recipe_path = Path(f"/tmp/w-sft-{tag}.yaml")
    recipe_path.write_text(yaml.safe_dump(recipe))

    env = dict(os.environ, PYTHONPATH="/workspace", TRACKIO_SPACE_ID=TRACKIO_SPACE)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)

    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="model", exist_ok=True, private=False)

    # resume from the latest uploaded checkpoint if this is a relaunch
    out_dir = Path(recipe["output_dir"])
    try:
        remote = [f.path.split("/")[0] for f in api.list_repo_tree(upload_repo, repo_type="model")
                  if f.path.startswith("checkpoint-")]
        if remote:
            latest = sorted(remote, key=lambda n: int(n.split("-")[1]))[-1]
            logging.info("resuming from %s/%s", upload_repo, latest)
            snap = snapshot_download(upload_repo, repo_type="model", allow_patterns=f"{latest}/**")
            import shutil
            shutil.copytree(Path(snap) / latest, out_dir / latest, dirs_exist_ok=True)
            recipe["resume_from_checkpoint"] = str(out_dir / latest)
            recipe_path.write_text(yaml.safe_dump(recipe))
    except Exception as e:
        logging.warning("resume lookup failed: %s", e)

    stop = threading.Event()
    watcher = threading.Thread(target=_watch_checkpoints,
                               args=(recipe["output_dir"], upload_repo, stop), daemon=True)
    watcher.start()

    trainer = _trainer_python()
    logging.info("trainer python: %s", trainer)
    subprocess.run([trainer, "scripts/training/sft.py", str(recipe_path)],
                   cwd="/workspace", check=True, env=env)
    stop.set()
    upload_folder(folder_path=recipe["output_dir"], repo_id=upload_repo, repo_type="model",
                  commit_message=f"W SFT on {len(rows)} rows from {data_file} (Modal L4, tag {tag})")
    logging.info("uploaded final to %s", upload_repo)
    return upload_repo
