"""Track 1 GRPO (warm-started from the Modal SFT adapter) on Modal, one A100-40GB.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal run competition/modal_grpo.py

One container runs SGLang (4B, mem-fraction 0.45) + the VCV trainer (LoRA) side by side,
rollout over localhost:30000 — no HF Jobs spend. Downloads the SFT adapter from
Tonic/halo-kernel-sft-r1, generates kernelgen2 cases (seed 731), trains 30 steps alpha=0,
evaluates on the holdout split against the live server, uploads the arm to
Tonic/halo-kernel-grpo-r1-s731-a0.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
import urllib.request
from pathlib import Path

import modal
import yaml
from huggingface_hub import HfApi, snapshot_download, upload_folder

SFT_REPO = "Tonic/halo-kernel-sft-r1"
OUT_REPO = "Tonic/halo-kernel-grpo-r1-s731-a0"
SEED = 731
STEPS = 30

app = modal.App("halo-kernel-grpo")
image = (
    modal.Image.from_registry("cr.hf.co/tonic/halo-grpo:v12")  # HF container registry: halo sglang base + trl pinned into /usr/bin/python3
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .pip_install("trl==1.14.2")
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("examples/grpo/environmental/kernel", "/workspace/examples/grpo/environmental/kernel")
    .add_local_dir("halo", "/workspace/halo")
    .add_local_dir("scripts", "/workspace/scripts")
    .add_local_dir("examples", "/workspace/examples")
)


def _wait_health(url: str, tries: int = 120) -> None:
    for _ in range(tries):
        try:
            urllib.request.urlopen(url, timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise RuntimeError(f"rollout server not healthy at {url}")


@app.function(gpu="A100-40GB:2", image=image, secrets=[modal.Secret.from_name("halo-hf")], timeout=10800)
def train_grpo(upload_repo: str = OUT_REPO):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # 1. SFT warm-start adapter
    adapter_dir = snapshot_download(SFT_REPO, allow_patterns=["checkpoint-10/adapter_*", "checkpoint-10/*.json", "checkpoint-10/*.jinja"])
    adapter_dir = str(Path(adapter_dir) / "checkpoint-10")
    logging.info("sft adapter at %s", adapter_dir)

    # 2. fresh kernel cases (seed 731)
    subprocess.run(
        ["python", "-m", "competition.kernelgen2", "--output", "competition/data/kernels",
         "--device", "cuda", "--train", "24", "--holdout", "8", "--seed", str(SEED),
         "--holdout-families", "2"],
        cwd="/workspace", check=True,
    )

    # 3. rollout server (SGLang, base model; trainer weights sync every step)
    server_env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    server = subprocess.Popen(
        ["python", "-m", "sglang.launch_server", "--model-path", "Qwen/Qwen3-4B-Instruct-2507",
         "--host", "0.0.0.0", "--port", "30000", "--mem-fraction-static", "0.45",
         "--tool-call-parser", "qwen25", "--moe-runner-backend", "triton"],
        cwd="/workspace", env=server_env,
    )
    try:
        _wait_health("http://localhost:30000/health")
        logging.info("sglang healthy")

        # 4. trainer config: ziburu recipe, warm start, 30 steps, localhost rollout
        recipe = yaml.safe_load(Path("/workspace/examples/grpo/environmental/kernel/qwen3-4b-kernel-grpo.yaml").read_text())
        recipe["model_name_or_path"] = "Qwen/Qwen3-4B-Instruct-2507"
        recipe["resume_from_checkpoint"] = adapter_dir  # warm start from SFT LoRA checkpoint
        recipe["rollout_server_url"] = "http://localhost:30000"
        recipe["report_to"] = ["trackio"]
        recipe["max_steps"] = STEPS
        recipe["save_steps"] = STEPS
        recipe["output_dir"] = "/tmp/halo-kernel-grpo-r1"
        recipe["dataset"] = ["competition/data/kernels/train.jsonl"]
        recipe_path = Path("/tmp/grpo-modal.yaml")
        recipe_path.write_text(yaml.safe_dump(recipe))

        env = dict(os.environ, PYTHONPATH="/workspace", VCV_ALPHA="0", HALO_KERNEL_SEED=str(SEED),
                   CUDA_VISIBLE_DEVICES="1", MASTER_ADDR="127.0.0.1", MASTER_PORT="29511", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0",
                   TRACKIO_SPACE_ID="Tonic/halo-kernel-grpo-trackio")
        env.pop("PYTHONHOME", None)
        env.pop("VIRTUAL_ENV", None)
        probe = subprocess.run(["/usr/bin/python3", "-c", "import trl"], capture_output=True, env=env, cwd="/workspace")
        if probe.returncode != 0:
            logging.info("trl missing; installing into /usr/bin/python3 at runtime")
            subprocess.run(["/usr/bin/python3", "-m", "pip", "install", "--quiet", "--break-system-packages", "trl==1.14.2"], check=True, env=env, cwd="/workspace")
        logging.info("trainer python: /usr/bin/python3")
        subprocess.run(["/usr/bin/python3", "-m", "competition.train_ziburu_large_bit", str(recipe_path)],
                       cwd="/workspace", check=True, env=env)

        # 5. holdout eval against the live server
        eval_env = dict(os.environ, EVAL_URL="http://localhost:30000/v1", HALO_KERNEL_SEED=str(SEED))
        subprocess.run(
            ["python", "-m", "competition.eval_kernel", "--base_url", "http://localhost:30000/v1",
             "--model", adapter_dir, "--holdout", "8", "--seed", str(SEED)],
            cwd="/workspace", check=True, env=eval_env,
        )
    finally:
        server.terminate()

    # 6. upload the arm
    api = HfApi()
    api.create_repo(repo_id=upload_repo, repo_type="model", exist_ok=True, private=False)
    upload_folder(folder_path="/tmp/halo-kernel-grpo-r1", repo_id=upload_repo, repo_type="model",
                  commit_message=f"track1 GRPO warm-started from SFT, seed {SEED}, 30 steps, alpha=0 (Modal A100)")
    logging.info("uploaded to %s", upload_repo)
    return upload_repo


if __name__ == "__main__":
    with app.run():
        logging.info("%s", train_grpo.remote())
