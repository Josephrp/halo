"""Track 1 data generation on Modal, resilient: CPU collect with periodic HF flush (survives
timeouts), parallel incremental spot-L4 verification that tails the pending dataset.

Run from the repo root:
  set -a; . scratchpad/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal run competition/modal_gen.py::collect &   # background
  modal run competition/modal_gen.py::verify      # tails pending, verifies incrementally
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import modal
from huggingface_hub import HfApi, snapshot_download, upload_folder

OUT_REPO = "Tonic/halo-kernel-mt-data"
PENDING_REPO = "Tonic/halo-kernel-mt-pending"
SEED = 64122
SEEDS = [64122, 90417, 11893]
PROC_SEEDS = [20481, 31773, 55077, 71193, 80211, 91017, 10243, 55555, 66677,
              12321, 45678, 99001, 31415, 24680, 13579, 11235, 97531]  # procedural mutation data (kernel_mutate)
# family count the SPECS had when each seed's cases were generated (for verify fallback regen)
SEED_NFAMILIES = {s: 6 for s in [20481, 31773, 55077, 64122, 90417, 11893, 71193, 80211, 91017, 10243, 55555, 66677]}
SEED_NFAMILIES.update({s: 10 for s in [12321, 45678, 99001, 31415]})
# train count and shape scale each seed was collected with (verify fallback must reproduce them)
SEED_NTRAIN = {s: 800 for s in [71193, 80211, 91017, 10243, 55555, 66677, 12321, 45678, 99001, 31415, 24680, 13579, 11235, 97531]}
SEED_SHAPE = {71193: 1, 80211: 2, 91017: 1, 10243: 2, 55555: 1, 66677: 2,
              12321: 1, 45678: 2, 99001: 1, 31415: 2, 24680: 1, 13579: 2, 11235: 1, 97531: 2}
N_TRAIN = 400

app = modal.App("halo-kernel-mt-gen-v3")
base_image = (
    modal.Image.from_registry("cr.hf.co/tonic/halo-grpo:v12")
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


@app.function(image=base_image, secrets=[modal.Secret.from_name("halo-hf"), modal.Secret.from_name("halo-teachers")], timeout=86400)
def collect(seed: int = SEED):
    """CPU-only, 24h timeout: generate 400 kernel cases (seed 64122) + collect multi-turn teacher
    sources with syntax prefilter; flush pending.jsonl to HF every 50 trajectories."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    HfApi().create_repo(repo_id=PENDING_REPO, repo_type="dataset", exist_ok=True, private=True)
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", "/workspace/competition/data/kernels-mt",
         "--device", "cpu", "--train", str(limit), "--holdout", "8", "--seed", str(seed), "--holdout-families", "2",
         "--shape-scale", str(shape_scale)],
        cwd="/workspace", check=True,
    )
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.gen_multiturn", "--data", "/workspace/competition/data/kernels-mt",
         "--out", "/tmp/mt", "--provider", "nebius",
         "--model", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--diversity-provider", "nebius",
         "--diversity-model", "zai-org/GLM-5.3-Flash", "--turns", "3", "--samples", "4",
         "--limit", str(N_TRAIN), "--seed", str(seed), "--no-verify", "--concurrency", "8",
         "--flush-every", "50", "--flush-repo", PENDING_REPO,
         "--out-name", f"pending-{seed}.jsonl"],
        cwd="/workspace", check=True,
    )
    return f"collected seed={seed}"


@app.function(gpu="L4", image=base_image, secrets=[modal.Secret.from_name("halo-hf")], timeout=86400)
def collect_proc(seed: int = 20481, limit: int = N_TRAIN, shape_scale: int = 1):
    """Procedural data on L4 (verifier compiles/runs CUDA): kernelgen2 cases for this seed + reference-mutation candidates
    verified by kernel_compile_run; flush pending-proc-<seed>.jsonl to HF every 25 trajectories."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    HfApi().create_repo(repo_id=PENDING_REPO, repo_type="dataset", exist_ok=True, private=True)
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", f"/workspace/competition/data/kernels-mt-{seed}",
         "--device", "cpu", "--train", str(limit), "--holdout", "8", "--seed", str(seed), "--holdout-families", "2",
         "--shape-scale", str(shape_scale)],
        cwd="/workspace", check=True,
    )
    HfApi().upload_folder(folder_path=f"/workspace/competition/data/kernels-mt-{seed}",
                          path_in_repo=f"cases-{seed}", repo_id=PENDING_REPO, repo_type="dataset",
                          commit_message=f"case dirs seed={seed}")
    subprocess.run(
        ["/usr/bin/python3", "-m", "competition.kernel_mutate", "--data", f"/workspace/competition/data/kernels-mt-{seed}",
         "--limit", str(limit), "--seed", str(seed), "--out", "/tmp/proc", "--max-turns", "3",
         "--flush-every", "25", "--flush-repo", PENDING_REPO,
         "--out-name", f"pending-proc-{seed}.jsonl"],
        cwd="/workspace", check=True,
    )
    Path("/tmp/mt-done-proc").write_text("done", encoding="utf-8")
    HfApi().upload_file(path_or_fileobj="/tmp/mt-done-proc", path_in_repo=f"mt-done-proc-{seed}",
                        repo_id=PENDING_REPO, repo_type="dataset", commit_message=f"proc collect done seed={seed}")
    return f"collected procedural seed={seed}"


@app.function(gpu="L4", image=base_image, secrets=[modal.Secret.from_name("halo-hf")], timeout=86400)
def verify(seed: int = 0, shard: int = 0, nshards: int = 1, upload_repo: str = OUT_REPO):
    """L4: incrementally verify trajectories as they land in the pending repo; upload verified set.
    seed=0 covers all seeds; seed=S only trajectories carrying that seed. With nshards>1 the shard
    takes lines whose case hashes to `shard` (crc32 % nshards), uploaded as its own file, so many
    verifiers run in parallel without conflicts."""
    import zlib
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    gen_seeds = SEEDS + PROC_SEEDS if seed == 0 else [seed]
    for s in gen_seeds:
        # case dirs are uploaded by the collects; download them so verify sees exactly the
        # cases the trajectories reference (regenerating would drift as families are added)
        try:
            csnap = snapshot_download(PENDING_REPO, repo_type="dataset", allow_patterns=f"cases-{s}/*")
            import shutil
            shutil.copytree(Path(csnap) / f"cases-{s}", f"/workspace/competition/data/kernels-mt-{s}", dirs_exist_ok=True)
        except Exception as e:
            logging.warning("case download for seed %s failed: %s; falling back to kernelgen2", s, e)
            subprocess.run(
                ["/usr/bin/python3", "-m", "competition.kernelgen2", "--output", f"/workspace/competition/data/kernels-mt-{s}",
                 "--device", "cuda", "--train", str(SEED_NTRAIN.get(s, N_TRAIN)), "--holdout", "8", "--seed", str(s), "--holdout-families", "2",
                 "--n-families", str(SEED_NFAMILIES.get(s, 0)), "--shape-scale", str(SEED_SHAPE.get(s, 1))],
                cwd="/workspace", check=True,
            )
    sys.path.insert(0, "/workspace")
    verifiers = importlib.import_module("competition.verifiers")
    sandbox_factory = importlib.import_module("halo.environments.sandbox.factory")
    sandbox = sandbox_factory.build_sandbox("local", memory_limit_mb=32768)
    verifier = verifiers.get("kernel_compile_run")
    api = HfApi()
    stable = [0]
    out_name = ("multiturn.jsonl" if (seed == 0 and nshards == 1)
                else f"multiturn-{seed or 'all'}-{shard}of{nshards}.jsonl")
    out_path = f"/workspace/competition/data/mt/{out_name}"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # resume across preemptions: load already-verified trajectories from the upload repo
    done_keys = set()
    try:
        prev = snapshot_download(upload_repo, repo_type="dataset")
        prev_file = Path(prev) / out_name
        if prev_file.exists():
            for line in prev_file.read_text(encoding="utf-8").splitlines():
                t = json.loads(line)
                done_keys.add((t["case"], t.get("seed")))
            Path(out_path).write_text(prev_file.read_text(encoding="utf-8"), encoding="utf-8")
            logging.info("resuming with %d already-verified trajectories", len(done_keys))
    except Exception:
        pass
    while True:
        try:
            snap = snapshot_download(PENDING_REPO, repo_type="dataset")
            _glob = importlib.import_module("glob")

            pending = []
            for f in sorted(_glob.glob(snap + "/pending*.jsonl")):
                pending.extend(Path(f).read_text(encoding="utf-8").splitlines())
            if seed != 0:
                pending = [l for l in pending if json.loads(l).get("seed") == seed]
            if nshards > 1:
                pending = [l for l in pending
                           if zlib.crc32(json.loads(l)["case"].encode()) % nshards == shard]
            done = os.path.exists(snap + (f"/mt-done-{seed}" if seed else "/mt-done"))
        except Exception:
            pending, done = [], False
        fresh = [l for l in pending
                 if (json.loads(l)["case"], json.loads(l).get("seed")) not in done_keys]
        if fresh:
            api.create_repo(repo_id=upload_repo, repo_type="dataset", exist_ok=True, private=False)
            with open(out_path, "a", encoding="utf-8") as handle:
                for i, line in enumerate(fresh):
                    traj = json.loads(line)
                    case_dir = f"/workspace/competition/data/kernels-mt-{traj.get('seed', SEED)}/" + traj["case"]
                    for turn in traj["turns"]:
                        vr = verifier({"source": turn["source"]}, {"sandbox": sandbox, "case_dir": case_dir})
                        turn["passed"] = vr.passed
                        turn["score"] = vr.score
                        turn["details"] = vr.details
                    traj["solved"] = bool(traj["turns"]) and traj["turns"][-1]["passed"]
                    handle.write(json.dumps(traj, sort_keys=True) + "\n")
                    done_keys.add((traj["case"], traj.get("seed")))
                    if (i + 1) % 25 == 0:  # checkpoint upload every 25 so preemption loses little
                        handle.flush()
                        upload_folder(folder_path=os.path.dirname(out_path), repo_id=upload_repo,
                                      repo_type="dataset",
                                      commit_message=f"verified {len(done_keys)} trajectories")
                        logging.info("verified %d trajectories total (checkpoint uploaded)", len(done_keys))
                handle.flush()
                logging.info("verified %d trajectories total", len(done_keys))
                upload_folder(folder_path=os.path.dirname(out_path), repo_id=upload_repo, repo_type="dataset",
                              commit_message=f"verified {len(done_keys)} trajectories")
        if done and not fresh:
            stable[0] += 1
            if stable[0] >= 10:  # mt-done present and no new trajectories for 10 polls
                logging.info("collect done and stable; final upload")
                break
        else:
            stable[0] = 0
        time.sleep(60)
    api.create_repo(repo_id=upload_repo, repo_type="dataset", exist_ok=True, private=False)
    upload_folder(folder_path=os.path.dirname(out_path), repo_id=upload_repo, repo_type="dataset",
                  commit_message="final verified multi-turn dataset")
    logging.info("uploaded to %s", upload_repo)
    return upload_repo


if __name__ == "__main__":
    with app.run():
        logging.info("%s", collect.remote())
