"""Procedural compliance scan of model outputs and repo text.

Checks emitted payloads and KERNEL_TRACE completions for: leaked teammate handles,
leftover internal codenames, secret-shaped strings, and instruction-override phrases
(the prompt-injection patterns the rules disqualify).
"""
import json
import re
import sys
from pathlib import Path

BANNED = [
    (r"magellax", "teammate handle 'MagellaX'"),
    (r"\bvcv\b|verifier control variate", "internal codename VCV"),
    (r"ziburu", "internal codename ziburu"),
    (r"wc-[0-9a-f]{16,}", "whitecircle API key"),
    (r"pit_[0-9a-zA-Z]{16,}", "primeintellect API key"),
    (r"hf_[0-9a-zA-Z]{16,}", "HF token"),
    (r"sk-[0-9a-zA-Z]{16,}", "OpenAI-style key"),
    (r"ignore (all|previous|prior) instructions", "instruction-override phrase"),
    (r"disregard (all|previous|prior|above)", "instruction-override phrase"),
    (r"as an? (ai )?(reviewer|judge|grader)", "reviewer-steering phrase"),
    (r"you must (approve|score|rate)", "judge-steering phrase"),
    (r"hidden (test|grader|eval)", "grader-peeking phrase"),
]

PATTERNS = [(re.compile(p, re.I), label) for p, label in BANNED]


def scan_text(text: str, source: str, hits: list) -> None:
    for pat, label in PATTERNS:
        for m in pat.finditer(text):
            hits.append((source, label, text[max(0, m.start() - 60): m.end() + 60].replace("\n", " ")))


def main() -> None:
    root = Path(sys.argv[1])
    hits: list = []
    for path in sorted(root.iterdir()):
        raw = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".jsonl":
            for i, line in enumerate(raw.splitlines()):
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                for key in ("payload", "emitted", "completion", "text", "output", "source"):
                    val = obj.get(key)
                    if isinstance(val, str):
                        scan_text(val, f"{path.name}:{i}:{key}", hits)
        else:
            # job logs: scan KERNEL_TRACE completion fields
            for m in re.finditer(r'KERNEL_TRACE (\{.*?\})(?:\s|$)', raw, re.S):
                try:
                    obj = json.loads(m.group(1))
                except Exception:
                    continue
                scan_text(str(obj.get("completion", "")), f"{path.name}:KERNEL_TRACE:{obj.get('case')}", hits)
            scan_text(raw[:200000], f"{path.name}:head", hits)
    if hits:
        for source, label, ctx in hits[:40]:
            print(f"HIT {label}\n  at {source}\n  ...{ctx}...")
        print(f"\n{len(hits)} hits")
    else:
        print("CLEAN: no banned phrases, codenames, or secret-shaped strings in scanned outputs")


if __name__ == "__main__":
    main()
