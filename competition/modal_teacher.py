"""Modal teacher generation + sandbox verification for the 18-family kernel set (W v2 data).

For each train case in competition/data/kernels18/train.jsonl, sample K kernels from a
sponsor provider (nebius/openrouter), grade every one with the full verifier AND the proxy
in the sandbox, and upload to Tonic/halo-kernel-traj-v2:

  teacher.jsonl      all rows incl. geom_speedup (full + proxy verdicts, seconds)
  sft.jsonl          verified-only {prompt, completion} rows
  calibration.json   per-family proxy/full agreement, timing, AND mean/median geom_speedup
  manifest.json      copied from kernels18

Run from halo-private root:
  set -a; . ../scratchpad-ref/modal.env; . ../scratchpad-ref/hf.env; . ../scratchpad-ref/nebius.env; set +a
  export PYTHONIOENCODING=utf-8 MODAL_IMAGE_BUILDER_VERSION=2025.06
  modal run competition/modal_teacher.py::gen --tag v2
"""

from __future__ import annotations

import modal

OUT_DATASET = "Tonic/halo-kernel-traj-v2"
PROBS_REPO = "Tonic/halo-kernel-probs-18"  # cases are downloaded at runtime, not bundled (image builds were stalling)

app = modal.App("halo-kernel-teacher-r2")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_TOKEN": __import__("os").environ.get("HF_TOKEN", ""),
        "OPENROUTER_API_KEY": __import__("os").environ.get("OPENROUTER_API_KEY", ""),
        "NEBIUS_API_KEY": __import__("os").environ.get("NEBIUS_API_KEY", ""),
    })
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


@app.function(gpu="L4", image=image, timeout=21600)
def gen(tag: str = "v2", samples: int = 8, provider: str = "nebius",
        model: str = "", limit: int = 0, seed: int = 4242) -> dict:
    import json
    import logging
    import sys
    from pathlib import Path

    import yaml
    from huggingface_hub import HfApi, upload_file

    import inspect

    import yaml as _yaml
    from competition.api_providers import chat
    from competition.teacher_gen import calibration_stats, verified_sft_rows
    from halo.environments.sandbox.factory import build_sandbox
    from halo.environments.tasks.coding.kernels import extract_kernel_source, run_kernel_verifier

    def _grade(sandbox, case_dir, source, proxy_tests):
        # compat: ft-hf-kernel-rl uses submission=/task_yml=/reference_src= kwargs;
        # ft-hf-weightspace uses files=/yml_name= positional protocol
        task_yml = _yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
        proxy_yml = dict(task_yml, tests=task_yml["tests"][:proxy_tests], benchmarks=task_yml["benchmarks"][:1])
        task_py = (case_dir / "task.py").read_text(encoding="utf-8")
        reference_src = (case_dir / "reference.py").read_text(encoding="utf-8")
        if "submission" in inspect.signature(run_kernel_verifier).parameters:
            v, fs = run_kernel_verifier(sandbox, submission=source, task_py=task_py,
                                        task_yml=_yaml.safe_dump(task_yml), reference_src=reference_src, timeout=120.0)
            pv, ps = run_kernel_verifier(sandbox, submission=source, task_py=task_py,
                                        task_yml=_yaml.safe_dump(proxy_yml), reference_src=reference_src, timeout=120.0)
        else:
            files = {"submission.py": source, "task.py": task_py, "task.yml": _yaml.safe_dump(task_yml),
                     "reference.py": reference_src}
            v, fs = run_kernel_verifier(sandbox, files, "task.yml", 120.0)
            pfiles = dict(files, task_yml=_yaml.safe_dump(proxy_yml))
            pv, ps = run_kernel_verifier(sandbox, pfiles, "task.yml", 120.0)
        return v, fs, pv, ps

    logging.basicConfig(level=logging.INFO, force=True)
    logging.getLogger().setLevel(logging.INFO)
    from huggingface_hub import snapshot_download
    data = Path(snapshot_download(PROBS_REPO, repo_type="dataset"))
    rows = [json.loads(l) for l in (data / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    model = model or "Qwen/Qwen3-4B-Instruct-2507"
    logging.info("loaded %d rows, provider=%s model=%s", len(rows), provider, model)
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    logging.info("sandbox ready")

    def dump(rs):
        return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rs)

    teacher_rows: list[dict] = []
    done_cases: set[str] = set()
    try:  # resume: reload partial progress uploaded by a previous (timed-out) run
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(OUT_DATASET, "teacher_partial.jsonl", repo_type="dataset")
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                tr = json.loads(line)
                teacher_rows.append(tr)
                done_cases.add(tr["case"])
        logging.info("resumed %d rows over %d cases from teacher_partial.jsonl", len(teacher_rows), len(done_cases))
    except Exception as e:
        logging.info("no partial progress to resume (%s)", e)
    for i, row in enumerate(rows):
        if row["case"] in done_cases:
            continue
        case_dir = data / row["case"]
        family = row["case"].rsplit("_", 1)[0]
        for _ in range(samples):
            try:
                res = chat(provider, model, [{"role": "user", "content": row["prompt"]}],
                           max_tokens=1024, temperature=0.8)
                source = extract_kernel_source(res.text)
                if "def custom_kernel" not in source:
                    continue
                verdict, full_s, proxy_verdict, proxy_s = _grade(sandbox, case_dir, source, 1)
                tr = {
                    "seed": seed, "case": row["case"], "family": family,
                    "prompt": row["prompt"], "completion": res.text, "source": source,
                    "full_verdict": verdict, "full_seconds": full_s,
                    "geom_speedup": (verdict or {}).get("geom_speedup"),
                    "proxy_verdict": proxy_verdict, "proxy_seconds": proxy_s,
                    "provider": provider, "request_id": res.request_id,
                }
                teacher_rows.append(tr)
            except Exception as e:
                logging.warning("sample failed on case %s: %s", row["case"], e)
        logging.info("case %d/%d done, %d rows", i + 1, len(rows), len(teacher_rows))
        if (i + 1) % 64 == 0:  # checkpoint partial progress so a retry does not lose work
            try:
                from huggingface_hub import upload_file as _up
                _up(path_or_fileobj=dump(teacher_rows).encode(), path_in_repo="teacher_partial.jsonl",
                    repo_id=OUT_DATASET, repo_type="dataset", commit_message=f"partial {len(teacher_rows)} rows @ case {i+1}")
                logging.info("uploaded partial teacher rows: %d", len(teacher_rows))
            except Exception as e:
                logging.warning("partial upload failed: %s", e)

    sft = verified_sft_rows(teacher_rows)
    cal = calibration_stats(teacher_rows)
    # speedup per family (the W track's headline metric) on top of agreement/timing
    fam_speed: dict[str, dict] = {}
    for r in teacher_rows:
        v = r.get("full_verdict") or {}
        if v.get("all_pass") and r.get("geom_speedup") is not None:
            fam_speed.setdefault(r["family"], []).append(float(r["geom_speedup"]))
    for fam, vals in fam_speed.items():
        cal["families"].setdefault(fam, {})["n_speedup_pass"] = len(vals)
        cal["families"][fam]["mean_geom_speedup"] = sum(vals) / len(vals)
        cal["families"][fam]["max_geom_speedup"] = max(vals)

    api = HfApi()
    upload_file(path_or_fileobj=dump(teacher_rows).encode(), path_in_repo="teacher.jsonl",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message=f"teacher trajectories ({tag}, {len(teacher_rows)} rows)")
    upload_file(path_or_fileobj=dump(sft).encode(), path_in_repo="sft.jsonl",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message=f"verified SFT rows ({tag}, {len(sft)})")
    upload_file(path_or_fileobj=json.dumps(cal, indent=2).encode(), path_in_repo="calibration.json",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message=f"calibration incl. speedup ({tag})")
    upload_file(path_or_fileobj=(data / "manifest.json").read_bytes(), path_in_repo="manifest.json",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message="kernels18 manifest")
    upload_file(path_or_fileobj=(data / "holdout.jsonl").read_bytes(), path_in_repo="holdout.jsonl",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message="kernels18 holdout")
    card = (
        "---\nlicense: apache-2.0\ntags: [halo-competition, whitecircle-halo-competition, kernels]\n---\n\n"
        "# halo-kernel-traj-v2\n\nTeacher trajectories + verifier results for the 18-family procedural kernel set "
        "(kernelgen2, seed 4242, shape-scale 4; 512 train cases / 16 families, 24 holdout cases / 2 reserved families). "
        "Every completion graded in-sandbox with the full verifier and the proxy; rows carry all_pass, geom_speedup, "
        "and wall seconds. sft.jsonl = verified-only rows. Procedurally generated; no third-party kernel data. "
        "For the White Circle Halo Competition (track ft-hf). Team lead: @Josephrp.\n"
    )
    upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                repo_id=OUT_DATASET, repo_type="dataset", commit_message="traj-v2 card")
    return {"teacher": len(teacher_rows), "sft": len(sft), "families": len(cal["families"])}


if __name__ == "__main__":
    print(gen.remote(sys.argv[1] if len(sys.argv) > 1 else "v2"))
