"""Track 1 SFT on Modal (cheapest viable GPU: L4 24GB) instead of HF Jobs.

Run from the repo root with modal env + builder version set:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal secret create halo-hf HF_TOKEN=<hf token>   # once
  modal run competition/modal_sft.py

The function downloads the verified SFT data from the public HF dataset repo, converts
it to messages format, runs Halo's SFT on one L4, and uploads the LoRA to
Tonic/halo-kernel-sft-r1 (or --upload-repo). GPU is billed per second of runtime only.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import modal
from huggingface_hub import HfApi, hf_hub_download, upload_folder

REPO = "Tonic/halo-kernel-teacher-data"
OUT_REPO = "Tonic/halo-kernel-sft-r1"

app = modal.App("halo-kernel-sft")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("examples", "/workspace/examples")
)


@app.function(
    gpu="L4",  # 24 GB, cheapest GPU that fits 4B bf16 LoRA SFT (~$0.79/hr, per-second billing)
    image=image,
    secrets=[modal.Secret.from_name("halo-hf")],
    timeout=7200,
)
def train_sft(upload_repo: str = OUT_REPO):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src = hf_hub_download(REPO, "sft.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in Path(src).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = Path("/tmp/kernel-sft-messages.jsonl")
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["completion"]},
            ]}) + "\n")
    logging.info("sft rows: %d", len(rows))

    subprocess.run(
        ["python", "scripts/training/sft.py", "examples/sft/kernel/qwen3-4b-kernel-sft.yaml"],
        cwd="/workspace", check=True,
    )

    api = HfApi()  # token from the halo-hf secret env
    api.create_repo(repo_id=upload_repo, repo_type="model", exist_ok=True, private=False)
    upload_folder(folder_path="/tmp/halo-kernel-sft-r1", repo_id=upload_repo, repo_type="model",
                  commit_message="track1 SFT on 73 sandbox-verified kernel solutions (Modal L4, seed 731)")
    logging.info("uploaded to %s", upload_repo)
    return upload_repo


if __name__ == "__main__":
    with app.run():
        logging.info("%s", train_sft.remote())
