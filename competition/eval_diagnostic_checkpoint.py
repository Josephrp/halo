"""Score a diagnostic checkpoint on a disjoint generated case split."""

import argparse
import collections
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from competition.diagnostic_environment import DiagnosticEnvironment
from competition.diagnostic_world import DiagnosticEnv, suggested_evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--split", choices=("train", "holdout"), default="holdout")
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    successes = 0
    outcomes = []
    invalid = 0
    actions: collections.Counter[str] = collections.Counter()
    with torch.inference_mode():
        for seed in range(args.count):
            world = DiagnosticEnv(seed, args.split, budget=8, horizon=4)
            messages = [
                {"role": "system", "content": DiagnosticEnvironment.SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(world.observation(), sort_keys=True, separators=(",", ":"))},
            ]
            while not world.prefix.done:
                tokens = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
                )["input_ids"].to(model.device)
                output = model.generate(
                    tokens,
                    attention_mask=torch.ones_like(tokens),
                    max_new_tokens=1,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                answer = tokenizer.decode(output[0, tokens.shape[1] :], skip_special_tokens=True)
                choice = answer.strip().upper()
                choice = choice if len(choice) == 1 and choice in "ABCDEFGHIJ" else ""
                selected = next((a for a in world.case.actions if a.id == choice), None)
                evidence = (
                    suggested_evidence(world.case, world.prefix, selected.choice)
                    if selected and selected.kind == "commit"
                    else ()
                )
                before_invalid = world.prefix.invalid
                world.step(choice, evidence=evidence)
                invalid += world.prefix.invalid - before_invalid
                actions[choice or "<invalid>"] += 1
                if not world.prefix.done:
                    messages.extend(
                        [
                            {"role": "assistant", "content": answer},
                            {
                                "role": "user",
                                "content": json.dumps(world.observation(), sort_keys=True, separators=(",", ":")),
                            },
                        ]
                    )
            success = int(world.result().task_success)
            successes += success
            outcomes.append(str(success))
            if (seed + 1) % 32 == 0:
                sys.stdout.write(f"{args.label}: {seed + 1}/{args.count}, successes={successes}\n")
                sys.stdout.flush()

    sys.stdout.write(
        "diagnostic_eval "
        + json.dumps(
            {
                "label": args.label,
                "model": args.model,
                "split": args.split,
                "count": args.count,
                "strict_success": successes,
                "success_bits": "".join(outcomes),
                "invalid_actions": invalid,
                "action_counts": dict(actions),
            },
            sort_keys=True,
        )
        + "\n"
    )
    sys.stdout.flush()


if __name__ == "__main__":
    main()
