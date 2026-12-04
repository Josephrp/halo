"""GPU-free kernel eval through a sponsor token provider (OpenRouter / Nebius).

Same protocol as ``competition.eval_kernel`` (register the kernel env, score a holdout
JSONL), but the rollout goes to an OpenAI-compatible API instead of a local SGLang server,
so the judge-facing eval command needs no HF Jobs GPU at all. Grading still happens in the
local sandbox via the KernelEnvironment verifier. Each episode's trace records the
provider, model, request id and token usage for the partner-track report.

    python3 -m competition.eval_kernel_api --provider openrouter \
        --api-model Qwen/Qwen3-4B-Instruct-2507 \
        --dataset competition/data/kernels/holdout.jsonl --split holdout \
        --prompt_field prompt --context_fields case \
        --env_kwargs '{"cases_root": "competition/data/kernels", "sandbox_backend": "local", "grade_memory_mb": 32768}' \
        --num_examples 8
"""

import argparse
import json
import sys

from competition.api_providers import chat
from halo.environments.episodes.messages import task_prompt
from halo.environments.registry import build_environment, register_environment

try:
    from halo.environments.tasks.coding.kernels import KernelEnvironment, append_kernel_trace
except ImportError:  # stock image: use the bundled copy shipped next to this file
    from competition.kernel_env_bundle import KernelEnvironment, append_kernel_trace  # noqa: E402

register_environment("kernel", lambda config: KernelEnvironment(**config), override=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["openrouter", "nebius"], required=True)
    parser.add_argument("--api-model", required=True, help="model id on the provider, e.g. Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="holdout")
    parser.add_argument("--prompt_field", default="prompt")
    parser.add_argument("--context_fields", default="case")
    parser.add_argument("--env_kwargs", required=True, help="JSON for KernelEnvironment")
    parser.add_argument("--num_examples", type=int, default=8)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    env = build_environment("kernel", json.loads(args.env_kwargs))
    with open(args.dataset, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh][: args.num_examples]
    prompts = [r[args.prompt_field] for r in rows]
    contexts = [{args.context_fields: r[args.context_fields]} for r in rows]
    episode_ids, _ = env.reset(prompts, contexts)

    rewards = []
    for i, eid in enumerate(episode_ids):
        result = chat(
            args.provider,
            args.api_model,
            [
                {"role": "system", "content": "You are a GPU kernel engineer. Reply with one Python file defining `custom_kernel(data)`. No tests, no explanation, no markdown fences."},
                {"role": "user", "content": task_prompt(prompts[i])},
            ],
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        step = env.step([eid], [result.text])[0]
        traj = step.trajectory
        info = traj.info
        append_kernel_trace({
            "seed": "",
            "case": info.get("case_dir", "").rsplit("/", 1)[-1],
            "family": info.get("case_dir", "x").rsplit("/", 1)[-1].rsplit("_", 1)[0],
            "prompt": task_prompt(prompts[i]),
            "completion": result.text,
            "source": info.get("kernel_source", ""),
            "verdict": {"all_pass": info.get("kernel_all_pass"), "n_pass": info.get("kernel_n_pass"),
                        "n_tests": info.get("kernel_n_tests"), "geom_speedup": info.get("kernel_speedup"),
                        "error": info.get("kernel_error")},
            "proxy_verdict": {"all_pass": info.get("kernel_proxy_pass"), "geom_speedup": info.get("kernel_proxy_q")},
            "full_seconds": info.get("kernel_full_seconds", 0.0),
            "proxy_seconds": info.get("kernel_proxy_seconds", 0.0),
            "proxy_pass_full_fail": info.get("kernel_proxy_pass_full_fail", False),
            "provider": result.provider,
            "api_model": result.model,
            "request_id": result.request_id,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        })
        rewards.append(traj.total_reward)
        sys.stdout.write(f"[{i + 1}/{len(episode_ids)}] reward={traj.total_reward:.4f} request={result.request_id}" + chr(10))
    env.cleanup(episode_ids)
    sys.stdout.write(f"overall: n={len(rewards)}  mean_reward={sum(rewards) / max(1, len(rewards)):.3f}  success@1={sum(1 for r in rewards if r > 0) / max(1, len(rewards)):.3f}" + chr(10))


if __name__ == "__main__":
    sys.exit(main())
