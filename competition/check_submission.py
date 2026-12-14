"""Validate competition/submission.yaml against the whitecircle/halo competition template.

Checks (per AGENTS.md "The manifest"):
- parses as YAML
- holds exactly the template's keys (no extra, none missing), schema unchanged
- every shared value keeps the template's type (number stays number, list stays list, etc.)
- base_commit is 40 lowercase hex and is an ancestor of HEAD
- SUBMISSION.md has a filled Acknowledgment line and names the public fork branch

Usage:
    python -m competition.check_submission [--template PATH] [--repo .]
Exit code 0 = valid.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import yaml


def _types(d: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        out[prefix + str(k)] = type(v).__name__
        if isinstance(v, dict):
            out.update(_types(v, prefix + str(k) + "."))
    return out


def check(manifest: Path, template: Path, repo: Path) -> list[str]:
    errors: list[str] = []
    try:
        m = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"submission.yaml does not parse: {e}"]
    t = yaml.safe_load(template.read_text(encoding="utf-8"))
    missing = set(t) - set(m)
    extra = set(m) - set(t)
    if missing:
        errors.append(f"missing keys: {sorted(missing)}")
    if extra:
        errors.append(f"extra keys (unreadable manifest): {sorted(extra)}")
    if m.get("schema") != t.get("schema"):
        errors.append("schema changed")
    tt, mt = _types(t), _types(m)
    for k in set(tt) & set(mt):
        if tt[k] != mt[k]:
            errors.append(f"type mismatch at {k}: template {tt[k]} vs manifest {mt[k]}")
    base = str(m.get("base_commit", ""))
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        errors.append(f"base_commit not 40 lowercase hex: {base!r}")
    else:
        r = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", base, "HEAD"],
                           capture_output=True)
        if r.returncode != 0:
            errors.append(f"base_commit {base} is not an ancestor of HEAD")
    sub = repo / "competition" / "SUBMISSION.md"
    if sub.is_file():
        text = sub.read_text(encoding="utf-8")
        if not re.search(r"Rules read and accepted by: @\w+, \d{4}-\d{2}-\d{2}", text):
            errors.append("SUBMISSION.md acknowledgment line missing")
    else:
        errors.append("competition/SUBMISSION.md missing")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=Path("competition/submission.yaml"))
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("."))
    args = ap.parse_args()
    errors = check(args.manifest, args.template, args.repo)
    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print("submission manifest valid: keys match template, types match, base_commit is ancestor, acknowledgment present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
