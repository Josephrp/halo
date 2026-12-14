"""F-model SFT v2 on Modal L4: train on the ws4 dataset (Tonic/halo-ws-data-ws4).

ws4 rows are chat messages (user: emit prompt incl. optional fixed scales; assistant: verified
reference payload JSON) across Qwen3-4B/1.7B/0.6B + gpt-oss-20b blocks and 6 quant configs.
LoRA rank 64 on Qwen3-4B, max_length 4096, 2 epochs, periodic checkpoint upload + trackio.

Eval-side accounting (not training): speedup/size are measured by competition/ws_ab.py
(payload_bytes / checkpoint_bytes + ppl) in the A/B harness, so the manifest reports both.

Run from halo-private root:
  set -a; . ../scratchpad-ref/modal.env; . ../scratchpad-ref/hf.env; set +a
  export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONIOENCODING=utf-8
  modal run competition/modal_f_sft_v2.py::train_f_sft_v2 --tag v2
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

import modal
from huggingface_hub import HfApi, upload_folder

OUT_REPO = "Tonic/halo-ws-f-sft-v2"
DATASET = "Tonic/halo-ws-data-ws4"
TRACKIO_SPACE = "Tonic/halo-trackio"

app = modal.App("halo-ws-f-sft-v2")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_TOKEN": __import__("os").environ.get("HF_TOKEN", ""),
    })
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("examples", "/workspace/examples")
    .add_local_dir("scripts", "/workspace/scripts")
)


def _trainer_python() -> str:
    for cand in ("python", "/usr/bin/python3"):
        if subprocess.run([cand, "-c", "import torch, transformers"], capture_output=True).returncode == 0:
            subprocess.run([cand, "-m", "pip", "install", "--quiet", "trl==1.14.2", "trackio", "wandb", "clearml"],
                           capture_output=True)
            if subprocess.run([cand, "-c", "import trl, trackio, wandb, clearml"], capture_output=True).returncode == 0:
                return cand
    raise RuntimeError("no working trainer python found")


def _watch_checkpoints(out_dir: str, upload_repo: str, stop: threading.Event) -> None:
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


@app.function(gpu="L4", image=image, timeout=28800)
def train_f_sft_v2(
    upload_repo: str = OUT_REPO,
    tag: str = "v2",
    epochs: float = 2.0,
    rank: int = 64,
    max_length: int = 4096,
    save_steps: int = 100,
    seed: int = 4242,
    max_rows: int = 0,
) -> dict:
    import yaml
    from huggingface_hub import hf_hub_download, snapshot_download as _snap

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src = hf_hub_download(DATASET, "train.jsonl", repo_type="dataset")
    rows = [json.loads(l) for l in Path(src).read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_rows:
        rows = rows[:max_rows]
    logging.info("ws4 train rows: %d", len(rows))

    msg_path = Path(f"/tmp/f-sft-v2-{tag}.jsonl")
    with msg_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({"messages": r["messages"]}) + "\n")

    recipe = {
        "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
        "dataset": [str(msg_path)],
        "conversation_field": "messages",
        "assistant_message_template": "<|im_start|>assistant\n",
        "use_peft": True, "lora_r": rank, "lora_alpha": 2 * rank,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "num_train_epochs": epochs,
        "gradient_accumulation_steps": 16,
        "learning_rate": 1.0e-4,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 8,
        "bf16": True,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "max_length": max_length,
        "logging_steps": 5,
        "seed": seed,
        "data_seed": seed,
        "output_dir": f"/tmp/halo-ws-f-sft-{tag}",
        "report_to": ["trackio"],
        "trackio_space_id": TRACKIO_SPACE,
    }
    recipe_path = Path(f"/tmp/f-sft-v2-{tag}.yaml")
    recipe_path.write_text(yaml.safe_dump(recipe))

    env = dict(os.environ, PYTHONPATH="/workspace", TRACKIO_SPACE_ID=TRACKIO_SPACE)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)

    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="model", exist_ok=True, private=False)

    out_dir = Path(recipe["output_dir"])
    try:
        remote = [f.path.split("/")[0] for f in api.list_repo_tree(upload_repo, repo_type="model")
                  if f.path.startswith("checkpoint-")]
        if remote:
            latest = sorted(remote, key=lambda n: int(n.split("-")[1]))[-1]
            logging.info("resuming from %s/%s", upload_repo, latest)
            snap = _snap(upload_repo, repo_type="model", allow_patterns=f"{latest}/**")
            import shutil
            shutil.copytree(Path(snap) / latest, out_dir / latest, dirs_exist_ok=True)
            recipe["resume_from_checkpoint"] = str(out_dir / latest)
            recipe_path.write_text(yaml.safe_dump(recipe))
    except Exception as e:
        logging.warning("resume lookup failed: %s", e)

    stop = threading.Event()
    watcher = threading.Thread(target=_watch_checkpoints, args=(recipe["output_dir"], upload_repo, stop), daemon=True)
    watcher.start()

    trainer = _trainer_python()
    logging.info("trainer python: %s", trainer)
    subprocess.run([trainer, "scripts/training/sft.py", str(recipe_path)],
                   cwd="/workspace", check=True, env=env)
    stop.set()
    upload_folder(folder_path=recipe["output_dir"], repo_id=upload_repo, repo_type="model",
                  commit_message=f"F SFT v2 on ws4 ({len(rows)} rows, rank {rank}, tag {tag})")
    logging.info("uploaded final to %s", upload_repo)
    return {"repo": upload_repo, "rows": len(rows)}


if __name__ == "__main__":
    print(train_f_sft_v2.remote(sys.argv[1] if len(sys.argv) > 1 else "v2"))
