"""Generate disjoint public diagnostic cases for Halo training and evaluation."""

import argparse
import json
from pathlib import Path

from competition.diagnostic_world import DiagnosticEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "holdout"), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=4)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for seed in range(args.count):
            world = DiagnosticEnv(seed, args.split, budget=args.budget, horizon=args.horizon)
            prompt = json.dumps(world.observation(), sort_keys=True, separators=(",", ":"))
            handle.write(json.dumps({"prompt": prompt, "seed": seed, "split": args.split}) + "\n")


if __name__ == "__main__":
    main()
