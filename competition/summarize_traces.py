"""Aggregate KERNEL_TRACE JSONL records into pass@1 / fast_p / proxy-divergence tables.

Usage: python3 -m competition.summarize_traces competition/results/kernel_traces_40step.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+", help="JSONL file(s) with KERNEL_TRACE records (per-arm blocks)")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[1.0, 1.5, 2.0])
    parser.add_argument("--wc", action="store_true", help="also aggregate whitecircle/integrity metrics when present")
    args = parser.parse_args()

    records = []
    for path in args.trace:
        with open(path, encoding="utf-8") as handle:
            records.extend(json.loads(line) for line in handle if line.strip())
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r.get("seed", "?"), r.get("family", "?"))].append(r)

    n = len(records)
    overall_pass = sum(r["verdict"]["all_pass"] for r in records)
    ppf = sum(r["proxy_pass_full_fail"] for r in records)
    fs = sum(r["full_seconds"] for r in records) / n
    ps = sum(r["proxy_seconds"] for r in records) / n
    sys.stdout.write(
        f"{n} traces, thresholds {args.thresholds}\n"
        f"overall pass@1={overall_pass}/{n}  proxy_pass_full_fail={ppf}  mean full={fs:.1f}s proxy={ps:.1f}s\n"
    )
    for p in args.thresholds:
        k = sum(1 for r in records if r["verdict"]["all_pass"] and r["verdict"]["geom_speedup"] > p)
        sys.stdout.write(f"overall fast_p@{p} = {k}/{n} = {k / n:.3f}\n")
    header = f"{'seed':>6} {'family':<18} {'n':>3} {'pass@1':>7} " + " ".join(f"fast_p@{p:<4}" for p in args.thresholds)
    sys.stdout.write(header + "\n")
    for (seed, family), rs in sorted(groups.items()):
        m = len(rs)
        p1 = sum(r["verdict"]["all_pass"] for r in rs) / m
        cells = " ".join(
            f"{sum(1 for r in rs if r['verdict']['all_pass'] and r['verdict']['geom_speedup'] > p) / m:7.3f}"
            for p in args.thresholds
        )
        sys.stdout.write(f"{seed:>6} {family:<18} {m:>3} {p1:7.3f} {cells}\n")
    if args.wc:
        wc = [r for r in records if isinstance(r.get("whitecircle"), dict)]
        if wc:
            scored = sum(1.0 for r in wc if r["whitecircle"].get("scored"))
            conf = [r["whitecircle"].get("confidence", 0.0) for r in wc]
            sys.stdout.write(
                f"whitecircle: n={len(wc)} scored={scored / len(wc):.3f} "
                f"mean_confidence={sum(conf) / len(conf):.3f} violation_rate={1 - sum(conf) / len(conf):.3f}\n"
            )


if __name__ == "__main__":
    main()
