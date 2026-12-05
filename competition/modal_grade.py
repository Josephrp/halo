"""Batch-grade submitted kernels on Modal (partner best-use track: modal).

Runs the same check_implementation protocol as the KernelEnvironment verifier on Modal's
per-second-billed GPUs instead of HF Jobs, for data prep / offline analysis. Requires
MODAL_TOKEN_ID / MODAL_TOKEN_SECRET and Modal credits; grading here never touches HF Jobs.

    modal run competition/modal_grade.py -- --cases competition/data/kernels \
        --submissions subs.jsonl --out modal_grades.jsonl

subs.jsonl rows: {"case": "<case dir name>", "source": "<python>"}.
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--submissions", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("modal_grades.jsonl"))
    args = parser.parse_args()

    import modal  # noqa: PLC0415 (optional dependency, only on the Modal host)

    app = modal.App("halo-kernel-grade")
    image = (
        modal.Image.from_registry("pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime")
        .pip_install("pyyaml")
        .add_local_python_source("competition.modal_grade_shim")
        .add_local_dir(args.cases, "/cases")
    )

    @app.function(image=image, gpu="L4", timeout=600)
    def grade_remote(case: str, source: str) -> dict:
        from competition.modal_grade_shim import grade_one  # noqa: PLC0415 (runs inside the Modal container)

        return grade_one("/cases", case, source)

    with open(args.submissions, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    with args.out.open("w") as out:
        for r in rows:
            res = grade_remote.remote(r["case"], r["source"])
            out.write(json.dumps(res) + "\n")
            sys.stdout.write(json.dumps(res) + chr(10))
    sys.stdout.write(f"wrote {len(rows)} grades to {args.out}" + chr(10))


if __name__ == "__main__":
    main()
