"""Launch matched alpha=0 vs alpha=0.5 kernel-VCV pilots on Hugging Face Jobs, cost-optimized.

Run from the repository root with a Jobs-only HF_TOKEN in the environment:
    python -m competition.launch_kernel_cloud --smoke                      # ~$1 pipeline check
    python -m competition.launch_kernel_cloud --seeds 731,732,733          # 3-seed matched run

One cheap rollout-server Job is shared by every seed and arm; one trainer Job loops
over seeds x alphas sequentially. CUDA 13 needs SM80+, so T4 is never used. Cost
model (Jobs bill by the minute of wall time, so slower-cheaper GPUs can lose):
trainer l40sx1 ($1.80/hr, 48GB fits 4B bf16 LoRA) + server l4x1 ($0.80/hr, 24GB
fits SGLang 4B) gives the lowest total for the 3-seed matched run, about $9-13 in
HF credits; a single-seed pilot is about $2-3; the 0.6B smoke on l4x1 about $1.
"""

import argparse
import base64
import io
import json
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
import uuid
from pathlib import Path

from huggingface_hub import run_job

# The hopper image ships sm_90 cubins only, so the trainer needs an h200; on rtx-pro-6000
# (sm_120) pass --trainer-image public.ecr.aws/whitecircle/halo:blackwell-1.3.0 instead.
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0"


def bundle_competition(root: Path) -> str:
    source_files = (
        "__init__.py",
        "ziburu_large_bit_lib.py",
        "ziburu_large_bit.py",
        "kernelgen.py",
        "kernelgen2.py",
        "summarize_traces.py",
        "eval_kernel.py",
        "eval_kernel_api.py",
        "api_providers.py",
        "launch_kernel_cloud.py",
        "model_card.py",
        "train_ziburu_large_bit.py",
    )
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for filename in source_files:
            path = root / "competition" / filename
            archive.add(path, arcname=path.relative_to(root).as_posix())
        # The stock image predates the kernel environment and its example configs: ship the
        # repo's module (train_ziburu_large_bit falls back to this copy) and the recipes the
        # bootstrap opens. Stock scripts/ and examples/ already exist at /workspace in the image.
        kernels = root / "halo" / "environments" / "tasks" / "coding" / "kernels.py"
        archive.add(kernels, arcname="competition/kernel_env_bundle.py")
        for recipe in ("qwen3-4b-kernel-lora.yaml", "qwen3-4b-kernel-grpo.yaml"):
            path = root / "examples" / "grpo" / "environmental" / "kernel" / recipe
            archive.add(path, arcname=path.relative_to(root).as_posix())
    return base64.b64encode(stream.getvalue()).decode("ascii")


def load_wc_term(args: argparse.Namespace) -> dict | None:
    """Load the whitecircle reward term when --wc is set; fill environment/weight from flags."""
    if not args.wc:
        return None
    path = Path(args.wc_term_json)
    if path.exists():
        term = json.loads(path.read_text(encoding="utf-8"))
    else:
        term = {"source": "whitecircle", "name": "integrity",
                "policies": ["df20face-56a4-4f05-9512-379296835e96"], "view": "final",  # policy ID, not name: the API matches conditions by id
                "on_error": "neutral", "request_timeout": 20, "max_retries": 2}
    if args.wc_environment_id:
        term["environment_id"] = args.wc_environment_id
    term["weight"] = args.wc_weight
    term.setdefault("on_error", "neutral")
    if not term.get("environment_id") or term["environment_id"].startswith("REPLACE"):
        raise SystemExit("--wc needs --wc-environment-id or a filled term.json environment_id")
    return term


def wc_rewards_block(term: dict | None) -> list[dict]:
    """The rewards block for the injected recipe: environment term + optional WC term."""
    block = [{"source": "environment"}]
    if term:
        block.append(term)
    return block


def _eval_cmd(args: argparse.Namespace) -> str:
    """The holdout eval command: GPU-free token-provider API when --eval-provider is set,
    else the in-group SGLang server. Inserted verbatim, so $VARs stay literal for bash."""
    if args.eval_provider:
        return (
            "python3 -m competition.eval_kernel_api \\\n"
            f"  --provider {args.eval_provider} \\\n"
            f"  --api-model {args.eval_api_model or args.model} \\\n"
            "  --dataset competition/data/kernels/holdout.jsonl \\\n"
            "  --split holdout \\\n"
            "  --prompt_field prompt \\\n"
            "  --context_fields case \\\n"
            "  --env_kwargs '{\"cases_root\": \"competition/data/kernels\", \"sandbox_backend\": \"local\", \"grade_memory_mb\": 32768}' \\\n"
            f"  --num_examples {args.holdout}"
        )
    return (
        'export EVAL_URL="http://${HF_NETWORK_GROUP_PREFIX}sglang:30000/v1"\n'
        "python3 -m competition.eval_kernel \\\n"
        "  --env_type kernel \\\n"
        "  --dataset competition/data/kernels/holdout.jsonl \\\n"
        "  --split holdout \\\n"
        "  --prompt_field prompt \\\n"
        "  --context_fields case \\\n"
        "  --env_kwargs '{\"cases_root\": \"competition/data/kernels\", \"sandbox_backend\": \"local\", \"grade_memory_mb\": 32768}' \\\n"
        '  --base_url "$EVAL_URL" \\\n'
        f"  --model {args.model} \\\n"
        f"  --num_examples {args.holdout}"
    )


def _base_eval_text(seed: int, args: argparse.Namespace) -> str:
    """Bash that evals the untrained base model on this seed's holdout (before any training)."""
    if not args.base_eval:
        return ""
    return f"""echo "=== seed {seed} base-model eval (before training) ==="
export HALO_KERNEL_SEED="{seed}"
{_eval_cmd(args)}
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="731", help="comma-separated training seeds")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--holdout", type=int, default=8)
    parser.add_argument("--upload-repo-prefix", default="", help="HF hub prefix (e.g. Tonic/halo-kernel-ziburu-large-bit) to upload each arm checkpoint to <prefix>-s<seed>-a<alpha>")
    parser.add_argument("--run-tag", default="", help="unique per-run suffix appended to every arm repo (<prefix>-<tag>-s<seed>-a<alpha>) so runs never overwrite each other; pilot weights stay reachable at their old revision regardless")
    parser.add_argument("--eval-provider", choices=["openrouter", "nebius"], default="",
                        help="run holdout evals through this token provider (GPU-free) instead of the SGLang server")
    parser.add_argument("--eval-api-model", default="", help="model id on the eval provider (default: --model)")
    parser.add_argument("--base-eval", action="store_true",
                        help="eval the untrained base model on each seed's holdout before training")
    parser.add_argument("--generator", choices=["kernelgen2", "kernelgen"], default="kernelgen2",
                        help="case generator: kernelgen2 = fresh instances from real workload specs (default), kernelgen = toy families")
    parser.add_argument("--shape-scale", type=int, default=1, help="kernelgen2 log2 size-range multiplier (bigger kernels = slower verifier, more proxy/full divergence)")
    parser.add_argument("--holdout-families", type=int, default=2,
                        help="workload families reserved exclusively for the holdout split")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--gens", type=int, default=2, help="num_generations per prompt (VCV needs >= 2)")
    parser.add_argument("--batch", type=int, default=2, help="per_device_train_batch_size")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--trainer-flavor", default="l40sx1",
                        help="l40sx1 (48GB) is the cost optimum for 4B bf16 LoRA: cheaper per hour than "
                             "A100/H200 and 2x faster than L4, and Jobs bill by the minute of wall time")
    parser.add_argument("--server-flavor", default="l4x1")
    parser.add_argument("--trainer-image", default=TRAINER_IMAGE)
    parser.add_argument("--server-image", default=SERVER_IMAGE)
    parser.add_argument("--timeout-minutes", type=int, default=360)
    parser.add_argument("--smoke", action="store_true", help="tiny pipeline check: 0.6B model, 2 steps")
    parser.add_argument("--smoke-gpu", default="rtx-pro-6000",
                        help="flavor for the smoke server job (rtx-pro-6000 is usually available; l4x1 often queues)")
    parser.add_argument("--smoke-trainer-gpu", default="",
                        help="flavor for the smoke trainer job; defaults to --smoke-gpu. The hopper image has no sm_120 cubins, so it cannot run on rtx-pro-6000 — use l40sx1/a100 there.")
    parser.add_argument("--wc", action="store_true",
                        help="add the White Circle integrity reward term (dedicated environment, view: final, on_error: neutral)")
    parser.add_argument("--wc-environment-id", default="", help="dedicated White Circle environment id")
    parser.add_argument("--wc-weight", type=float, default=0.25, help="weight of the WC term")
    parser.add_argument("--wc-term-json", default="competition/whitecircle/term.json",
                        help="term file (gitignored); overrides --wc-environment-id/--wc-weight")
    parser.add_argument("--warm-start", default="",
                        help="LoRA warm start as <repo>:<subfolder> (e.g. Tonic/halo-kernel-w-sft-fast:checkpoint-596); downloaded in the trainer job and set as resume_from_checkpoint")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds or args.steps < 1 or args.train < 1 or args.holdout < 1 or args.max_tokens < 64:
        parser.error("invalid seeds/steps/train/holdout/max-tokens")
    if args.smoke:
        args.model = "Qwen/Qwen3-0.6B"
        args.server_flavor = args.smoke_gpu
        args.trainer_flavor = args.smoke_trainer_gpu or args.smoke_gpu
        args.steps, args.train, args.holdout, args.max_tokens = 2, 8, 4, 512
        args.timeout_minutes = 90
    if args.gens < 2:
        parser.error("VCV needs num_generations >= 2")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    token = os.environ["HF_TOKEN"]
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    # Pre-flight (cost guard): refuse mismatches before any job exists, so a doomed
    # launch never bills. Halo's per-arch images ship one arch's cubins only.
    image_arch = {"hopper": {"h200"}, "blackwell": {"rtx-pro-6000"}}
    tag = args.trainer_image.rsplit(":", 1)[-1]
    for arch, flavors in image_arch.items():
        if tag.startswith(arch) and args.trainer_flavor not in flavors:
            parser.error(
                f"trainer image tag {tag!r} ships {arch} cubins only; flavor {args.trainer_flavor!r} "
                f"cannot run it (needs one of {sorted(flavors)})"
            )
    if args.server_flavor != args.trainer_flavor:
        parser.error("HF network groups pin one flavor per group; use the same --server-flavor and --trainer-flavor")
    # WC pre-flight: refuse to bill without the key or a usable term, before any job exists.
    wc_term = None
    if args.wc:
        if not os.environ.get("WHITECIRCLE_API_KEY"):
            parser.error("--wc requires WHITECIRCLE_API_KEY in the environment (never bill without it)")
        wc_term = load_wc_term(args)
    rewards_line = ""
    if wc_term:
        rewards_line = f"config['rewards'] = {json.dumps(wc_rewards_block(wc_term))}"
        logging.info("whitecircle term: %s", json.dumps(wc_term))
    warm_line = ""
    warm_dl = ""
    if args.warm_start:
        repo, _, sub = args.warm_start.partition(":")
        warm_dl = (
            "python3 -c \"from huggingface_hub import snapshot_download;"
            f"snapshot_download('{repo}', repo_type='model', allow_patterns=['{sub or ''}/**'])\"\n"
        )
        warm_line = f"config['resume_from_checkpoint'] = '{sub}' if '{sub}' else None"
        # snapshot lands under ~/.cache/huggingface/hub; point resume at it via HF hub cache path
        warm_line = (
            "import glob, json as _json\n"
            f"_snap = glob.glob('/root/.cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots/*/{sub or ''}')\n"
            "config['resume_from_checkpoint'] = _snap[0] if _snap else None\n"
            "# A warm-start LoRA checkpoint carries the SFT run's global_step; left as is it is\n"
            "# already past max_steps and the trainer exits having run zero steps. Reset the\n"
            "# step counter and drop optimizer/scheduler/rng state so only the weights carry over.\n"
            "if _snap:\n"
            "    from pathlib import Path as _P\n"
            "    _ts = _P(_snap[0]) / 'trainer_state.json'\n"
            "    if _ts.exists():\n"
            "        _s = _json.loads(_ts.read_text())\n"
            "        _s['global_step'] = 0\n"
            "        _s['log_history'] = []\n"
            "        _ts.write_text(_json.dumps(_s))\n"
            "    for _f in ('optimizer.pt', 'scheduler.pt', 'rng_state.pth', 'scaler.pt'):\n"
            "        _p = _P(_snap[0]) / _f\n"
            "        if _p.exists():\n"
            "            _p.unlink()"
        )
    root = Path(__file__).resolve().parents[1]
    encoded = bundle_competition(root)
    group = f"halo-kernel-ziburu-large-bit-{uuid.uuid4().hex[:8]}"
    timeout = f"{args.timeout_minutes}m"
    server = run_job(
        image=args.server_image,
        command=[
            "python3", "-m", "sglang.launch_server", "--model-path", args.model,
            "--host", "0.0.0.0", "--port", "30000", "--tp-size", "1",
            "--mem-fraction-static", "0.85", "--tool-call-parser", "qwen25", "--moe-runner-backend", "triton",
        ],
        flavor=args.server_flavor,
        timeout=timeout,
        name="halo-kernel-ziburu-large-bit-server",
        network_group=group,
        network_aliases=["sglang"],
        env={"NCCL_CUMEM_ENABLE": "1", "NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"},
        token=token,
    )
    logging.info("Server Job: %s %s flavor=%s", server.id, server.url, args.server_flavor)

    upload_prefix = args.upload_repo_prefix or ""
    if upload_prefix and args.run_tag:
        upload_prefix = f"{upload_prefix}-{args.run_tag}"
    shape_scale_arg = f" --shape-scale {args.shape_scale}" if args.generator == "kernelgen2" else ""
    seed_loop = "\n".join(
        f"""echo "=== seed {seed} ==="
python3 -m competition.{args.generator} --output competition/data/kernels --device cuda --train {args.train} --holdout {args.holdout} --seed {seed} --holdout-families {args.holdout_families}{shape_scale_arg}
if [ "{args.generator}" = "kernelgen" ]; then python3 -m competition.kernelgen --output competition/data/kernels --jsonl; fi
{_base_eval_text(seed, args)}for alpha in 0 0.5; do
  export VCV_ALPHA="$alpha"
  export HALO_KERNEL_SEED="{seed}"
  python3 - <<PY
import os
from pathlib import Path
import yaml
path = Path('examples/grpo/environmental/kernel/qwen3-4b-kernel-grpo.yaml')
config = yaml.safe_load(path.read_text())
config['model_name_or_path'] = '{args.model}'
config['rollout_server_url'] = 'http://' + os.environ['HF_NETWORK_GROUP_PREFIX'] + 'sglang:30000'
config['rollout_max_tokens'] = {args.max_tokens}
config['num_generations'] = {args.gens}
config['per_device_train_batch_size'] = {args.batch}
config['per_device_eval_batch_size'] = {args.batch}
config['max_steps'] = {args.steps}
config['save_steps'] = {args.steps}
config['save_strategy'] = 'steps'
config['output_dir'] = '/tmp/halo-kernel-s{seed}-alpha-' + os.environ['VCV_ALPHA']
config['seed'] = {seed}
config['data_seed'] = {seed}
{rewards_line}
{warm_line}
path.write_text(yaml.safe_dump(config))
PY
  echo "starting seed={seed} alpha=$alpha"
  torchrun --nproc_per_node=1 -m competition.train_ziburu_large_bit examples/grpo/environmental/kernel/qwen3-4b-kernel-grpo.yaml
  if [ -n "{upload_prefix}" ]; then
    python3 - <<PY
import os
from pathlib import Path
from huggingface_hub import HfApi, upload_folder
from competition.model_card import render_kernel_ziburu_card
out_dir = "/tmp/halo-kernel-s{seed}-alpha-" + os.environ["VCV_ALPHA"]
repo = "{upload_prefix}-s{seed}-a" + os.environ["VCV_ALPHA"].replace(".", "p")
# Descriptive competition model card (base model + license, purpose, command/seed/alpha,
# eval command, data provenance) instead of the TRL boilerplate.
Path(out_dir, "README.md").write_text(render_kernel_ziburu_card(
    seed={seed}, alpha=os.environ["VCV_ALPHA"], steps={args.steps}, gens={args.gens},
    batch={args.batch}, holdout={args.holdout},
    commit=os.environ.get("HALO_KERNEL_COMMIT", ""), job_id=os.environ.get("HF_JOB_ID", ""),
    run_tag="{args.run_tag}"))
HfApi().create_repo(repo_id=repo, repo_type="model", exist_ok=True)
upload_folder(folder_path=out_dir, repo_id=repo, repo_type="model", commit_message="kernel VCV checkpoint seed={seed} alpha=" + os.environ["VCV_ALPHA"] + " + model card")
print("uploaded to", repo)
PY
  fi
  {_eval_cmd(args)}
done"""
        for seed in seeds
    )
    bootstrap = f"""set -euo pipefail
# Cost guard: cancel the shared rollout server the moment this trainer job exits,
# so it never idles on the bill after training.
trap 'curl -s --max-time 30 -X POST -H "authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/jobs/Tonic/$HALO_SERVER_JOB_ID/cancel" >/dev/null 2>&1 || true' EXIT
cd /workspace
printf '%s' '{encoded}' | base64 -d | tar -xz
{warm_dl}for attempt in $(seq 1 120); do
  if python3 -c 'import os,urllib.request; urllib.request.urlopen("http://"+os.environ["HF_NETWORK_GROUP_PREFIX"]+"sglang:30000/health",timeout=5)' >/dev/null 2>&1; then
    echo 'SGLang server is healthy'
    break
  fi
  sleep 5
done
python3 -c 'import os,urllib.request; urllib.request.urlopen("http://"+os.environ["HF_NETWORK_GROUP_PREFIX"]+"sglang:30000/health",timeout=5)'
{seed_loop}
"""
    bash = shutil.which("bash")
    if bash:
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as fh:
                fh.write(bootstrap)
            proc = subprocess.run([bash, "-n", fh.name], capture_output=True, text=True)
            if proc.returncode != 0:
                parser.error("rendered trainer bootstrap fails bash -n: " + proc.stderr)
        except OSError:
            logging.warning("bash not executable from Python; skipping bootstrap syntax pre-flight")
    trainer = run_job(
        image=args.trainer_image,
        command=["bash", "-lc", bootstrap],
        flavor=args.trainer_flavor,
        timeout=timeout,
        name="halo-kernel-ziburu-large-bit-matched",
        network_group=group,
        env={
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_NET": "Socket",
            "NCCL_IB_DISABLE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            # One JSONL line per graded episode: prompt, completion, case, family, seed,
            # both verdicts + errors, both wall times, repo commit, job id.
            "HALO_KERNEL_TRACE": "/tmp/kernel_trace.jsonl",
            # The job's /workspace bundle has no .git; hand the launcher-side HEAD
            # to the tracer so every KERNEL_TRACE line carries the exact commit.
            "HALO_KERNEL_COMMIT": head_commit,
            "HF_TOKEN": token,
            "HALO_SERVER_JOB_ID": server.id,
            # WC key rides the trainer job's env (Jobs secrets cannot be created via API);
            # it is never inline in the command and never in run.command/eval_command.
            **({"WHITECIRCLE_API_KEY": os.environ["WHITECIRCLE_API_KEY"]} if wc_term else {}),
        },
        token=token,
    )
    logging.info("Trainer Job: %s %s flavor=%s seeds=%s", trainer.id, trainer.url, args.trainer_flavor, seeds)


if __name__ == "__main__":
    main()
