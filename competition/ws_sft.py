"""Build the Track 2 SFT dataset from *verified* configs + teacher rationales.

Input:  competition/data/ws/verified.jsonl  (produced by wsgen.py --verify in the GPU job)
Output: competition/data/ws/sft.jsonl rows {prompt, completion}
        prompt     = "Given layer <layer> of a 4B model, choose a quantization config."
        completion = config JSON + teacher rationale (why it passes the quality guard)
Only verified rows are used — the same verified-before-training rule as Track 1.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

PROMPT_TMPL = (
    "You are editing the weights of a 4B language model for efficient deployment.\n"
    "Layer: {layer}\nChoose a per-block symmetric quantization config "
    "(bits in 2/3/4, block in 32/64/128, pin on/off) that keeps perplexity delta "
    "within +0.5 of the base model. Answer with the config JSON and a one-sentence rationale."
)


def rationale(row: dict, teacher_fn=None) -> str:
    """Teacher rationale via provider; deterministic fallback if no teacher is wired."""
    cfg = row["config"]
    fallback = (
        f"bits={cfg['bits']} block={cfg['block']} pin={cfg['pin']} keeps ppl delta "
        f"{row['ppl_delta']} within guard while cutting weight memory to {row['mem_gb']} GB."
    )
    if teacher_fn is None:
        return fallback
    return teacher_fn(PROMPT_TMPL.format(layer=row["layer"]), json.dumps(cfg, sort_keys=True)) or fallback


def build_sft(verified_path: Path, out_path: Path, teacher_fn=None) -> int:
    rows = [json.loads(line) for line in verified_path.read_text().splitlines() if line.strip()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w") as f:
        for row in rows:
            prompt = PROMPT_TMPL.format(layer=row["layer"])
            completion = json.dumps(row["config"], sort_keys=True) + " # " + rationale(row, teacher_fn)
            f.write(json.dumps({"prompt": prompt, "completion": completion}) + "\n")
            n += 1
    return n


def main() -> None:
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verified", default="competition/data/ws/verified.jsonl")
    ap.add_argument("--out", default="competition/data/ws/sft.jsonl")
    args = ap.parse_args()
    n = build_sft(Path(args.verified), Path(args.out))
    logging.info("wrote %d SFT rows -> %s", n, args.out)


if __name__ == "__main__":
    main()
