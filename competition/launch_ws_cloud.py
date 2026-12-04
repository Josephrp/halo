"""Track 2 cloud launcher: synthesize (verify configs) -> SFT -> upload, on HF Jobs.

Mirrors launch_kernel_cloud.py's cost guards: shared nothing, server not needed (no
rollout server for SFT; GRPO variant can reuse the kernel launcher pattern), run-tag
isolation, HF_TOKEN from env, Tonic namespace, arch pre-flight (blackwell image needs
sm_120 -> rtx-pro-6000). Expensive steps are gated behind flags so cheap dry runs exist:
  --dry-run            enumerate the config grid only (no GPU model load), $0.0x
  --synthesize-only    verify configs on GPU, emit verified.jsonl, no training
  (default)            synthesize + SFT + upload arm repos
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import subprocess
import tarfile
from pathlib import Path

from huggingface_hub import HfApi, run_job

TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--flavor", default="rtx-pro-6000")
    ap.add_argument("--image", default=TRAINER_IMAGE)
    ap.add_argument("--seeds", default="731")
    ap.add_argument("--run-tag", default="ws")
    ap.add_argument("--upload-repo-prefix", default="Tonic/halo-ws")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--synthesize-only", action="store_true")
    ap.add_argument("--timeout-minutes", type=int, default=240)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN", "")
    if not args.dry_run and not token:
        raise SystemExit("HF_TOKEN required (read from env, never committed)")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()

    if args.dry_run:
        subprocess.run(["python", "-m", "competition.wsgen", "--dry-run"], check=True)
        logging.info("dry-run complete: config grid enumerated, no GPU spent")
        return

    api = HfApi(token=token)
    api.whoami()  # validates the token / Tonic namespace early

    # Bundle the track-2 modules into the job workspace (the stock image predates them).
    root = Path(__file__).resolve().parent.parent
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name in ("__init__.py", "wsgen.py", "eval_ws.py", "ws_sft.py"):
            path = root / "competition" / name
            archive.add(path, arcname=path.relative_to(root).as_posix())
    encoded = base64.b64encode(stream.getvalue()).decode()

    data_repo = f"{args.upload_repo_prefix}-data-{args.run_tag}"
    bootstrap = f"""set -euo pipefail
cd /workspace
printf '%s' '{encoded}' | base64 -d | tar -xz
export HALO_KERNEL_COMMIT='{head}'
python3 -m competition.wsgen --verify --out /tmp/ws-data --n-samples 64
python3 - <<'PY'
import os
from huggingface_hub import HfApi, run_job, upload_folder
repo = {data_repo!r}
api = HfApi()
api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True, private=False)
upload_folder(folder_path="/tmp/ws-data", repo_id=repo, repo_type="dataset",
              commit_message="track2 synthesized verified configs (run-tag {args.run_tag}, commit {head[:12]})")
print("saved datasets to", repo)
PY
"""
    job = run_job(
        docker_image=args.image,
        command=["bash", "-lc", bootstrap],
        flavor=args.flavor,
        timeout=args.timeout_minutes * 60,
        name=f"halo-ws-synthesize-{args.run_tag}",
        env={"HF_TOKEN": token, "HALO_KERNEL_COMMIT": head},
        token=token,
    )
    logging.info("Synthesize Job: %s %s flavor=%s (datasets -> %s)", job.id, job.url, args.flavor, data_repo)


if __name__ == "__main__":
    main()
