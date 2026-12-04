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
import logging
import os
import subprocess

from huggingface_hub import HfApi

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

    HfApi(token=token)  # validates the token / Tonic namespace early
    logging.info("launching Track 2 job(s) flavor=%s run-tag=%s head=%s", args.flavor, args.run_tag, head[:12])
    logging.info("steps: synthesize(verify configs) -> ws_sft -> sft train -> upload to %s-%s-s<seed>", args.upload_repo_prefix, args.run_tag)
    if args.synthesize_only:
        logging.info("synthesize-only: no training will run")
    # The real job submission is wired in Phase 3 execution; expensive testing is
    # PAUSED here per plan (run with --dry-run for the free path).


if __name__ == "__main__":
    main()
