"""Launch a small alpha=0 versus alpha=0.5 Halo pilot on Hugging Face Jobs.

Run from the repository root with a Jobs-only HF_TOKEN in the environment.
The same trainer Job rebuilds one SFT warm-start and runs both RL arms in turn.
The SGLang server is shared, but each trainer startup pushes its own initial weights.
"""

import argparse
import base64
import io
import logging
import os
import tarfile
import uuid
from pathlib import Path

from huggingface_hub import run_job


def bundle_competition(root: Path) -> str:
    source_files = (
        "__init__.py",
        "diagnostic_baseline.yaml",
        "diagnostic_environment.py",
        "diagnostic_warmstart.yaml",
        "diagnostic_world.py",
        "eval_diagnostic_checkpoint.py",
        "generate_diagnostic_data.py",
        "generate_diagnostic_sft.py",
        "launch_matched_cloud.py",
        "train_vcv.py",
        "vcv_trainer.py",
        "verifier_control_variate.py",
    )
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for filename in source_files:
            path = root / "competition" / filename
            archive.add(path, arcname=path.relative_to(root).as_posix())
    return base64.b64encode(stream.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    token = os.environ["HF_TOKEN"]
    root = Path(__file__).resolve().parents[1]
    encoded = bundle_competition(root)
    group = f"halo-vcv-s{args.seed}-{uuid.uuid4().hex[:8]}"
    server = run_job(
        image="public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0",
        command=[
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--host",
            "0.0.0.0",
            "--port",
            "30000",
            "--tp-size",
            "1",
            "--mem-fraction-static",
            "0.85",
            "--tool-call-parser",
            "qwen25",
            "--moe-runner-backend",
            "triton",
        ],
        flavor="h200",
        timeout="40m",
        name="halo-vcv-matched-pilot-server",
        network_group=group,
        network_aliases=["sglang"],
        env={"NCCL_CUMEM_ENABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"},
        token=token,
    )
    logging.info("Server Job: %s %s", server.id, server.url)

    bootstrap = f"""set -euo pipefail
cd /workspace
printf '%s' '{encoded}' | base64 -d | tar -xz
python3 -m competition.generate_diagnostic_sft --output competition/data/diagnostic_sft_train.jsonl --split train --count 512
python3 - <<'PY'
from pathlib import Path
import yaml
path = Path('competition/diagnostic_warmstart.yaml')
config = yaml.safe_load(path.read_text())
config['seed'] = {args.seed}
config['data_seed'] = {args.seed}
path.write_text(yaml.safe_dump(config))
PY
python3 scripts/training/sft.py competition/diagnostic_warmstart.yaml
python3 - <<'PY'
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base_name = 'Qwen/Qwen3-4B-Instruct-2507'
base = AutoModelForCausalLM.from_pretrained(base_name, torch_dtype=torch.bfloat16, device_map='cpu')
model = PeftModel.from_pretrained(base, '/tmp/diagnostic-warmstart/checkpoint-200')
model.merge_and_unload().save_pretrained('/tmp/diagnostic-merged', safe_serialization=True, max_shard_size='5GB')
AutoTokenizer.from_pretrained(base_name).save_pretrained('/tmp/diagnostic-merged')
print('warmstart_merged', flush=True)
PY
python3 -m competition.eval_diagnostic_checkpoint --model /tmp/diagnostic-merged --label warm --count 128
python3 -m competition.generate_diagnostic_data --output competition/data/diagnostic_train.jsonl --split train --count 64
for attempt in $(seq 1 120); do
  if python3 -c 'import os,urllib.request; urllib.request.urlopen("http://"+os.environ["HF_NETWORK_GROUP_PREFIX"]+"sglang:30000/health",timeout=5)' >/dev/null 2>&1; then
    echo 'SGLang server is healthy'
    break
  fi
  sleep 5
done
python3 -c 'import os,urllib.request; urllib.request.urlopen("http://"+os.environ["HF_NETWORK_GROUP_PREFIX"]+"sglang:30000/health",timeout=5)'
for alpha in 0 0.5; do
  export VCV_ALPHA="$alpha"
  python3 - <<'PY'
import os
from pathlib import Path
import yaml
path = Path('competition/diagnostic_baseline.yaml')
config = yaml.safe_load(path.read_text())
config['model_name_or_path'] = '/tmp/diagnostic-merged'
config['rollout_server_url'] = 'http://' + os.environ['HF_NETWORK_GROUP_PREFIX'] + 'sglang:30000'
config['max_steps'] = {args.steps}
config['save_steps'] = {args.steps}
config['save_strategy'] = 'steps'
config['output_dir'] = '/tmp/halo-vcv-alpha-' + os.environ['VCV_ALPHA']
config['rollout_actor_budget'] = 8
config['dataloader_num_workers'] = 0
config['seed'] = {args.seed}
config['data_seed'] = {args.seed}
path.write_text(yaml.safe_dump(config))
PY
  echo "starting_alpha=$alpha"
  torchrun --nproc_per_node=1 -m competition.train_vcv competition/diagnostic_baseline.yaml
  python3 -m competition.eval_diagnostic_checkpoint --model "/tmp/halo-vcv-alpha-$alpha/checkpoint-{args.steps}" --label "alpha_$alpha" --count 128
done
"""
    trainer = run_job(
        image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        command=["bash", "-lc", bootstrap],
        flavor="h200",
        timeout="40m",
        name="halo-vcv-matched-alpha-pilot",
        network_group=group,
        env={
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_NET": "Socket",
            "NCCL_IB_DISABLE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
        token=token,
    )
    logging.info("Trainer Job: %s %s", trainer.id, trainer.url)


if __name__ == "__main__":
    main()
