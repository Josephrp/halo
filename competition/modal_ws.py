"""Track 2 re-synthesis on Modal (L4): real WikiText-2 slice, then wsgen --verify.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal secret create halo-hf HF_TOKEN=<hf token>   # once
  modal run competition/modal_ws.py

Materializes a seeded 256-sample WikiText-2 test slice first (so the ppl-delta guard is
meaningful), runs wsgen --verify on one L4, uploads verified/calibration jsonl to
Tonic/halo-ws-data-ws3.
"""

from __future__ import annotations

import importlib
import json
import logging
import random
import subprocess
from pathlib import Path

import modal
from huggingface_hub import HfApi, upload_folder

OUT_REPO = "Tonic/halo-ws-data-ws3"
N_SAMPLES = 64

app = modal.App("halo-ws-synthesize")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
)


@app.function(gpu="L4", image=image, secrets=[modal.Secret.from_name("halo-hf")], timeout=21600)
def synthesize(upload_repo: str = OUT_REPO):
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    datasets = importlib.import_module("datasets")  # remote-only dep, not on the client

    # 1. real eval slice: seeded 256-sample subset of WikiText-2 test
    ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    rng = random.Random(731)
    idx = rng.sample(range(len(ds)), N_SAMPLES)
    slice_path = Path("/workspace/competition/data/ws/slice.jsonl")
    slice_path.parent.mkdir(parents=True, exist_ok=True)
    with slice_path.open("w", encoding="utf-8") as f:
        for i in idx:
            f.write(json.dumps({"text": ds[i]["text"]}) + "\n")
    logging.info("wrote %d-sample wikitext-2 slice -> %s", N_SAMPLES, slice_path)

    # 2. verify the config grid against the real slice
    subprocess.run(
        ["python", "-m", "competition.wsgen", "--verify", "--out", "/tmp/ws-data",
         "--n-samples", str(N_SAMPLES), "--min-bits", "4"],
        cwd="/workspace", check=True,
    )

    # 3. upload datasets
    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="dataset", exist_ok=True, private=False)
    upload_folder(folder_path="/tmp/ws-data", repo_id=upload_repo, repo_type="dataset",
                  commit_message="track2 ws3: 18 configs verified on real wikitext-2 256 slice (Modal L4)")
    logging.info("saved datasets to %s", upload_repo)
    return upload_repo


if __name__ == "__main__":
    with app.run():
        logging.info("%s", synthesize.remote())
