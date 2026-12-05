"""Build a DPO dataset from verified teacher rows: chosen = sandbox-verified kernel,
rejected = failed kernel for the SAME prompt/case. Failures are kept, not discarded.

Input:  teacher.jsonl rows with full_verdict (all_pass) and the extracted source.
Output: dpo.jsonl rows {prompt, chosen, rejected} — one row per (verified chosen,
failed rejected) pair for a case; if a case has several verified rows, pair each
rejected row with the first verified one (deterministic order).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path

_CODE_FENCE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def _source(completion: str) -> str:
    m = _CODE_FENCE.search(completion)
    return m.group(1) if m else completion


def build_dpo_rows(teacher_rows: list[dict]) -> list[dict]:
    """Deterministic chosen/rejected pairing per prompt."""
    chosen_by_prompt: dict[str, dict] = {}
    rejected_by_prompt: dict[str, list[dict]] = {}
    for row in teacher_rows:
        verdict = row.get("full_verdict") or {}
        src = _source(row.get("completion", ""))
        if "def custom_kernel" not in src:
            continue
        if verdict.get("all_pass"):
            chosen_by_prompt.setdefault(row["prompt"], row)
        else:
            rejected_by_prompt.setdefault(row["prompt"], []).append(row)
    rows = []
    for prompt, rejected_list in rejected_by_prompt.items():
        chosen = chosen_by_prompt.get(prompt)
        if chosen is None:
            continue  # no verified counterpart -> cannot form a preference pair
        for rej in rejected_list:
            rows.append({"prompt": prompt, "chosen": chosen["completion"], "rejected": rej["completion"]})
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", type=Path, required=True, help="teacher.jsonl with verdicts")
    ap.add_argument("--out", type=Path, required=True, help="dpo.jsonl output path")
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.teacher.read_text(encoding="utf-8").splitlines() if line.strip()]
    dpo = build_dpo_rows(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in dpo), encoding="utf-8")
    logging.info("dpo rows: %d from %d teacher rows -> %s", len(dpo), len(rows), args.out)


if __name__ == "__main__":
    main()
