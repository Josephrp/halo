"""Daytona fleet driver: runs the outstanding Halo experiments as a parallel fleet of
GPU sandboxes booted from a snapshot of the Halo image, with resume-on-failure.

Run locally from halo-private root:
  set -a; . ../scratchpad-ref/daytona.env; . ../scratchpad-ref/hf.env; set +a
  python competition/daytona_fleet.py launch   # build snapshot if needed, create fleet, run
  python competition/daytona_fleet.py status   # poll
  python competition/daytona_fleet.py cleanup  # delete all fleet sandboxes

Fleet (wall-time optimized, each job on its own GPU):
  fab base / ckpt300 / ckpt600 / final  -> Tonic/halo-ws-f-ab/ab_f_v2_*.json
  wsft v2                               -> Tonic/halo-kernel-w-sft-v2
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

SNAPSHOT_NAME = "halo-ft-fleet"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
REGION = "eu"
GPU_TYPES = ["RTX_4090", "RTX_5090", "L40S"]
FLEET_LABEL = "halo-fleet"

JOBS = [
    {"name": "fab-base",    "cmd": "python -m competition.daytona_jobs fab --tag v2_base --subfolder ''"},
    {"name": "fab-ckpt300", "cmd": "python -m competition.daytona_jobs fab --tag v2_ckpt300 --subfolder checkpoint-300"},
    {"name": "fab-ckpt600", "cmd": "python -m competition.daytona_jobs fab --tag v2_ckpt600 --subfolder checkpoint-600"},
    {"name": "fab-final",   "cmd": "python -m competition.daytona_jobs fab --tag v2_final --subfolder checkpoint-1012"},
    {"name": "wsft-v2",     "cmd": "python -m competition.daytona_jobs wsft --tag v2"},
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("fleet")


def client():
    from daytona import Daytona
    return Daytona()


def active_snapshot(d):
    """Return the snapshot if it is ACTIVE, else None. The Halo image is 26.5GB, over the
    20GB snapshot limit, so we normally boot sandboxes from the image directly."""
    listing = d.v0.snapshot.list()
    snaps = listing.items if hasattr(listing, "items") else list(listing)
    for s in snaps:
        if getattr(s, "name", None) == SNAPSHOT_NAME and "ACTIVE" in str(getattr(s, "state", "")):
            return s
    return None


def fleet_sandboxes(d):
    return [s for s in d.v0.list() if (s.labels or {}).get("fleet") == FLEET_LABEL]


WAVE3 = [
    {"name": "demo-v1", "cmd": "python -m competition.daytona_demo --out Tonic/halo-demo-v1"},
]

# Wave 4: full-scale parallel model building + head-to-head evals (wall-time optimized).
# fabx: F emits payloads for 96 fresh blocks per shard (3 shards, disjoint seeds).
# mat-x: materialize the UNION of all emitted blocks into a fuller model + ppl head-to-head.
# merge-w-v2: wait for W v2 SFT, merge into a full model.
# h2h jobs: serve merged full models, score accuracy (pass@1) + speed (geom speedup) vs ancestor.
WAVE4 = [
    {"name": "fabx-a", "cmd": "python -m competition.daytona_jobs fab --tag x_a --subfolder checkpoint-1012 --n-blocks 96 --seed 64122"},
    {"name": "fabx-b", "cmd": "python -m competition.daytona_jobs fab --tag x_b --subfolder checkpoint-1012 --n-blocks 96 --seed 90417"},
    {"name": "fabx-c", "cmd": "python -m competition.daytona_jobs fab --tag x_c --subfolder checkpoint-1012 --n-blocks 96 --seed 11893"},
    {"name": "mat-x",  "cmd": "python -m competition.daytona_materialize materialize --tag x --emitted ab_f_v2_final_emitted.jsonl,ab_f_x_a_emitted.jsonl,ab_f_x_b_emitted.jsonl,ab_f_x_c_emitted.jsonl,ab_f_final_emitted.jsonl --out Tonic/halo-ws-f-materialized-x"},
    {"name": "merge-w-v2", "cmd": "python -m competition.daytona_materialize merge --tag v2 --adapter Tonic/halo-kernel-w-sft-v2 --subfolder final --out Tonic/halo-kernel-w-sft-v2-merged --wait-minutes 480"},
    {"name": "h2h-w-fast", "cmd": "python -m competition.daytona_eval_h2h --model Tonic/halo-kernel-w-sft-fast-merged --label w-fast-merged --wait-minutes 240"},
    {"name": "h2h-w-v2",   "cmd": "python -m competition.daytona_eval_h2h --model Tonic/halo-kernel-w-sft-v2-merged --label w-v2-merged --wait-minutes 600"},
]

WAVE2 = [
    {"name": "mat-v2",        "cmd": "python -m competition.daytona_materialize materialize --tag v2_final --out Tonic/halo-ws-f-materialized-v2"},
    {"name": "merge-w-fast",  "cmd": "python -m competition.daytona_materialize merge --tag fast --adapter Tonic/halo-kernel-w-sft-fast --subfolder checkpoint-596 --out Tonic/halo-kernel-w-sft-fast-merged"},
]


def launch_jobs(d, jobs):
    from daytona.v0 import CreateSandboxFromSnapshotParams, CreateSandboxFromImageParams
    from daytona.v0.common.sandbox import Resources, GpuType
    env = {k: os.environ[k] for k in ("HF_TOKEN", "NEBIUS_API_KEY", "OPENROUTER_API_KEY") if os.environ.get(k)}
    comp = Path(__file__).parent
    snap = active_snapshot(d)
    existing = { (s.labels or {}).get("job"): s for s in fleet_sandboxes(d) }
    for job in jobs:
        if job["name"] in existing:
            log.info("job %s already has sandbox %s", job["name"], existing[job["name"]].id[:8])
            continue
        common = dict(target=REGION, env_vars=env,
                      labels={"fleet": FLEET_LABEL, "job": job["name"]},
                      auto_delete_interval=0, ttl_minutes=720)
        if snap is not None:
            params = CreateSandboxFromSnapshotParams(snapshot=SNAPSHOT_NAME, **common)
        else:
            log.info("no ACTIVE snapshot (%s is 26.5GB > 20GB limit); booting from image %s directly",
                     SNAPSHOT_NAME, HALO_IMAGE)
            params = CreateSandboxFromImageParams(
                image=HALO_IMAGE,
                resources=Resources(cpu=8, memory=32, disk=100, gpu=1, gpu_type=GpuType.RTX_4090),
                **common)
        sb = d.v0.create(params, timeout=2400)  # 26.5GB image pull is slow
        log.info("created sandbox %s for %s", sb.id[:8], job["name"])
        sb.wait_for_sandbox_start()
        # upload competition/ package (small, ~1MB)
        for f in comp.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                sb.fs.upload_file(str(f), f"/workspace/competition/{f.relative_to(comp)}")
        _b = Path(__file__).parent.parent / "halo/environments/tasks/coding/kernels.py"
        if _b.exists():
            sb.fs.upload_file(str(_b), "/workspace/competition/kernel_env_bundle.py")
        log.info("uploaded code to %s", sb.id[:8])
        from daytona.v0 import SessionExecuteRequest
        sid = f"job-{job['name']}"
        try:
            sb.process.create_session(sid)
        except Exception:
            pass
        req = SessionExecuteRequest(
            command=f"cd /workspace && export PYTHONIOENCODING=utf-8 && {job['cmd']} 2>&1 | tee /workspace/job.log",
            run_async=True,
        )
        cmd = sb.process.execute_session_command(session_id=sid, req=req, timeout=30)
        log.info("started job %s (cmd %s) on %s", job["name"], getattr(cmd, "cmd_id", "?"), sb.id[:8])


def launch():
    d = client()
    launch_jobs(d, JOBS)


def wave2():
    d = client()
    launch_jobs(d, WAVE2)


def wave3():
    d = client()
    launch_jobs(d, WAVE3)


def wave4():
    d = client()
    launch_jobs(d, WAVE4)


# Wave 5: multiply the base model - W (kernel) + F (weight-bits) SFT per supported family.
MM = [
    ("ministral8b", "mistralai/Ministral-3-8B-Instruct-2512-BF16"),
    ("gptoss20b",   "openai/gpt-oss-20b"),
    ("gemma4",      "google/gemma-4-26B-A4B-it"),
    ("luciole1b",   "OpenLLM-France/Luciole-1B-Instruct-1.1"),
]
WAVE5 = []
for _name, _base in MM:
    WAVE5.append({"name": f"w-{_name}",  "cmd": f"python -m competition.daytona_multimodel --base {_base} --name {_name} --task w --out Tonic/halo-kernel-w-sft-{_name} --epochs 1.0"})
    WAVE5.append({"name": f"f-{_name}",  "cmd": f"python -m competition.daytona_multimodel --base {_base} --name {_name} --task f --out Tonic/halo-ws-f-sft-{_name} --epochs 1.0"})


def wave5():
    d = client()
    launch_jobs(d, WAVE5)

# Wave 6: eval every produced model head-to-head vs its ancestor base.
WAVE6 = [
    {"name": f"eval-{_n}", "cmd": f"python -m competition.daytona_eval_all --name {_n} --base {_b} --w-adapter Tonic/halo-kernel-w-sft-{_n} --f-adapter Tonic/halo-ws-f-sft-{_n} --wait-minutes 600"}
    for _n, _b in MM
]

def wave6():
    d = client()
    launch_jobs(d, WAVE6)



def status():
    d = client()
    for s in fleet_sandboxes(d):
        job = (s.labels or {}).get("job", "?")
        try:
            logs = s.process.get_session_command_logs(f"job-{job}", "") if False else None
        except Exception:
            logs = None
        tail = ""
        try:
            r = s.process.exec("tail -c 600 /workspace/job.log 2>/dev/null || echo '<no log>'", timeout=20)
            tail = (r.result or "")[-400:].replace("\n", " | ")
        except Exception as e:
            tail = f"<err {e}>"
        print(f"[{s.id[:8]}] {job:12s} state={s.state} :: {tail}")


def cleanup():
    d = client()
    for s in fleet_sandboxes(d):
        log.info("deleting %s (%s)", s.id[:8], (s.labels or {}).get("job"))
        s.delete()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"launch": launch, "wave2": wave2, "wave3": wave3, "wave4": wave4, "wave5": wave5, "wave6": wave6, "status": status, "cleanup": cleanup}[cmd]()
