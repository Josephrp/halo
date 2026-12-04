"""Teacher generation with sandbox verification — Track 1, step 2.

For each procedural train case, sample K candidate kernels from a provider model
(OpenRouter/Nebius), grade EVERY candidate in the sandbox with the full verifier AND
the cheap proxy (separate sessions), and write:

- ``<out>/teacher.jsonl``    all rows: prompt, case, family, completion, full_verdict,
                             proxy_verdict, full_seconds, proxy_seconds  (calibration set)
- ``<out>/sft.jsonl``        verified-only rows (all_pass and kernel present) as
                             {prompt, completion} for SFT
- ``<out>/calibration.json`` proxy/full agreement + timing stats per family

Rule: nothing enters SFT unverified. Grading needs a GPU sandbox, so this runs inside
the Halo image (or on a GPU host); generation itself is provider-side and costs ~$0 HF.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from competition.api_providers import chat
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.kernels import extract_kernel_source, run_kernel_verifier


def verified_sft_rows(teacher_rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Verified-only SFT set: full verifier all_pass and a kernel was extracted."""
    out = []
    for row in teacher_rows:
        v = row.get("full_verdict") or {}
        if v.get("all_pass") and "def custom_kernel" in row.get("completion", ""):
            out.append({"prompt": row["prompt"], "completion": row["completion"]})
    return out


def calibration_stats(teacher_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Proxy-vs-full agreement and timing per family — decides whether VCV's q is usable."""
    by_family: dict[str, dict[str, Any]] = {}
    for row in teacher_rows:
        fam = row.get("family", "unknown")
        full_pass = bool((row.get("full_verdict") or {}).get("all_pass"))
        proxy_pass = bool((row.get("proxy_verdict") or {}).get("all_pass"))
        st = by_family.setdefault(
            fam, {"n": 0, "agree": 0, "proxy_pass_full_fail": 0, "full_s": 0.0, "proxy_s": 0.0}
        )
        st["n"] += 1
        st["agree"] += int(full_pass == proxy_pass)
        st["proxy_pass_full_fail"] += int(proxy_pass and not full_pass)
        st["full_s"] += float(row.get("full_seconds", 0.0))
        st["proxy_s"] += float(row.get("proxy_seconds", 0.0))
    for st in by_family.values():
        n = max(1, st["n"])
        st["agreement"] = st["agree"] / n
        st["proxy_pass_full_fail_frac"] = st["proxy_pass_full_fail"] / n
        st["mean_full_s"] = st["full_s"] / n
        st["mean_proxy_s"] = st["proxy_s"] / n
        st["proxy_time_saving"] = 1.0 - (st["mean_proxy_s"] / st["mean_full_s"] if st["mean_full_s"] else 0.0)
    return {"families": by_family, "n": len(teacher_rows)}


def _grade(sandbox, case_dir: Path, source: str, proxy_tests: int) -> tuple[dict, float, dict, float]:
    task_yml = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
    proxy_yml = dict(task_yml, tests=task_yml["tests"][:proxy_tests], benchmarks=task_yml["benchmarks"][:1])
    task_py = (case_dir / "task.py").read_text(encoding="utf-8")
    reference_src = (case_dir / "reference.py").read_text(encoding="utf-8")
    verdict, full_seconds = run_kernel_verifier(
        sandbox, submission=source, task_py=task_py, task_yml=yaml.safe_dump(task_yml),
        reference_src=reference_src, timeout=120.0)
    proxy_verdict, proxy_seconds = run_kernel_verifier(
        sandbox, submission=source, task_py=task_py, task_yml=yaml.safe_dump(proxy_yml),
        reference_src=reference_src, timeout=120.0)
    return verdict, full_seconds, proxy_verdict, proxy_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="kernelgen2 output dir with train.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="")
    parser.add_argument("--samples", type=int, default=8, help="candidates per case")
    parser.add_argument("--limit", type=int, default=0, help="max cases (0 = all)")
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--proxy-tests", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    model = args.model or "Qwen/Qwen3-4B-Instruct-2507"
    rows = [json.loads(line) for line in (args.data / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    sandbox = build_sandbox("local", memory_limit_mb=32768)
    args.out.mkdir(parents=True, exist_ok=True)

    teacher_rows: list[dict[str, Any]] = []
    with (args.out / "teacher.jsonl").open("w", encoding="utf-8") as handle:
        for i, row in enumerate(rows):
            case_dir = args.data / row["case"]
            family = row["case"].rsplit("_", 1)[0]
            for _ in range(args.samples):
                res = chat(args.provider, model, [{"role": "user", "content": row["prompt"]}],
                           max_tokens=args.max_tokens, temperature=0.8)
                source = extract_kernel_source(res.text)
                if "def custom_kernel" not in source:
                    continue
                verdict, full_s, proxy_verdict, proxy_s = _grade(sandbox, case_dir, source, args.proxy_tests)
                tr = {
                    "seed": args.seed, "case": row["case"], "family": family,
                    "prompt": row["prompt"], "completion": res.text, "source": source,
                    "full_verdict": verdict, "full_seconds": full_s,
                    "proxy_verdict": proxy_verdict, "proxy_seconds": proxy_s,
                    "provider": args.provider, "request_id": res.request_id,
                }
                teacher_rows.append(tr)
                handle.write(json.dumps(tr) + "\n")
            sys.stderr.write(f"case {i + 1}/{len(rows)} done" + chr(10))

    sft = verified_sft_rows(teacher_rows)
    with (args.out / "sft.jsonl").open("w", encoding="utf-8") as handle:
        for r in sft:
            handle.write(json.dumps(r) + "\n")
    (args.out / "calibration.json").write_text(json.dumps(calibration_stats(teacher_rows), indent=2), encoding="utf-8")
    sys.stdout.write(f"teacher rows: {len(teacher_rows)}, verified SFT rows: {len(sft)} -> {args.out}" + chr(10))


if __name__ == "__main__":
    main()
