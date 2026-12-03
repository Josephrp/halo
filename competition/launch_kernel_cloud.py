"""Launch a matched alpha=0 vs alpha=0.5 kernel-VCV pilot on Hugging Face Jobs.

Run from the repository root with a Jobs-only HF_TOKEN in the environment:
    python -m competition.launch_kernel_cloud --seed 731 --steps 20 --train 64 --holdout 16

The trainer Job generates the procedural dataset, runs both RL arms against one
SGLang server, and scores each on the held-out split with eval_env.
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
        "kernel_vcv.py",
        "kernel_vcv_trainer.py",
        "kernelgen.py",
        "launch_kernel_cloud.py",
        "train_kernel_vcv.py",
    )
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for filename in source_files:
            path = root / "competition" / filename
            archive.add(path, arcname=path.relative_to(root).as_posix())
        # The stock image predates the kernel environment: ship the repo's module so the
        # trainer can register it (train_kernel_vcv falls back to this copy).
        kernels = root / "halo" / "environments" / "tasks" / "coding" / "kernels.py"
        archive.add(kernels, arcname="competition/kernel_env_bundle.py")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--holdout", type=int, default=16)
    args = parser.parse_args()
    if args.steps < 1 or args.train < 1 or args.holdout < 1:
        parser.error("steps, train and holdout must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    token = os.environ["HF_TOKEN"]
    root = Path(__file__).resolve().parents[1]
    encoded = bundle_competition(root)
    group = f"halo-kernel-vcv-s{args.seed}-{uuid.uuid4().hex[:8]}"
    server = run_job(
        image="public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0",
        command=[
            "python3", "-m", "sglang.launch_server", "--model-path", "Qwen/Qwen3-4B-Instruct-2507",
            "--host", "0.0.0.0", "--port", "30000", "--tp-size", "1",
            "--mem-fraction-static", "0.85", "--tool-call-parser", "qwen25", "--moe-runner-backend", "triton",
        ],
        flavor="h200",
        timeout="60m",
        name="halo-kernel-vcv-server",
        network_group=group,
        network_aliases=["sglang"],
        env={"NCCL_CUMEM_ENABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"},
        token=token,
    )
    logging.info("Server Job: %s %s", server.id, server.url)

    bootstrap = f"""set -euo pipefail
cd /workspace
printf '%s' '{encoded}' | base64 -d | tar -xz
python3 -m competition.kernelgen --output competition/data/kernels --device cuda --train {args.train} --holdout {args.holdout} --seed {args.seed}
python3 -m competition.kernelgen --output competition/data/kernels --jsonl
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
path = Path('examples/grpo/environmental/kernel/qwen3-4b-kernel-vcv.yaml')
config = yaml.safe_load(path.read_text())
config['rollout_server_url'] = 'http://' + os.environ['HF_NETWORK_GROUP_PREFIX'] + 'sglang:30000'
config['max_steps'] = {args.steps}
config['save_steps'] = {args.steps}
config['save_strategy'] = 'steps'
config['output_dir'] = '/tmp/halo-kernel-alpha-' + os.environ['VCV_ALPHA']
config['seed'] = {args.seed}
config['data_seed'] = {args.seed}
path.write_text(yaml.safe_dump(config))
PY
  echo "starting_alpha=$alpha"
  torchrun --nproc_per_node=1 -m competition.train_kernel_vcv examples/grpo/environmental/kernel/qwen3-4b-kernel-vcv.yaml
  python3 scripts/environments/inference/eval_env.py \\
    --env_type kernel \\
    --dataset competition/data/kernels/holdout.jsonl \\
    --split holdout \\
    --prompt_field prompt \\
    --context_fields case \\
    --env_kwargs "{{\\"cases_root\\": \\"competition/data/kernels\\", \\"sandbox_backend\\": \\"local\\", \\"grade_memory_mb\\": 8192}}" \\
    --base_url http://localhost:30000/v1 \\
    --model /tmp/halo-kernel-alpha-$alpha/checkpoint-{args.steps} \\
    --num_examples {args.holdout}
done
"""
    trainer = run_job(
        image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        command=["bash", "-lc", bootstrap],
        flavor="h200",
        timeout="60m",
        name="halo-kernel-vcv-matched-pilot",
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
