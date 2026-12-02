"""Generate supervised one-token actions from the public diagnostic proxy."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from competition.diagnostic_environment import DiagnosticEnvironment
from competition.diagnostic_world import DiagnosticEnv, candidate_proxy, suggested_evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "holdout"), required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    examples = 0
    wins = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for seed in range(args.count):
            world = DiagnosticEnv(seed, args.split, budget=8, horizon=4)
            while not world.prefix.done:
                prompt = json.dumps(world.observation(), sort_keys=True, separators=(",", ":"))
                proxy = candidate_proxy(world.case, world.prefix)
                choice = proxy.ids[int(np.argmax(proxy.q))]
                handle.write(
                    json.dumps(
                        {
                            "messages": [
                                {"role": "system", "content": DiagnosticEnvironment.SYSTEM_PROMPT},
                                {"role": "user", "content": prompt},
                                {"role": "assistant", "content": choice},
                            ]
                        }
                    ) + "\n"
                )
                examples += 1
                action = next(a for a in world.case.actions if a.id == choice)
                evidence = (
                    suggested_evidence(world.case, world.prefix, action.choice)
                    if action.kind == "commit" else ()
                )
                world.step(choice, evidence=evidence)
            wins += int(world.result().task_success)
    logging.basicConfig(level=logging.INFO)
    logging.info(
        "Generated %s state-action examples from %s %s cases; proxy recovered %s/%s cases",
        examples, args.count, args.split, wins, args.count,
    )


if __name__ == "__main__":
    main()
