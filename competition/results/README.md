# Kernel-VCV 40-step matched run — results

HF Jobs, rtx-pro-6000 x2 (trainer `6b11ed549a452457e1864041` COMPLETED 8418s, server
`6b11ed539a452457e186403f`), repo commit `1d36d3ee`, blackwell-1.3.0 trainer image.
Config: Qwen3-4B-Instruct-2507 LoRA GRPO, seeds 731/732/733 x alpha {0, 0.5}, 40 steps,
64 train / 8 holdout cases, whole-family-disjoint holdout (`--holdout-families 2`),
gens=2, batch=2, max_tokens=1024. Eval is the holdout split scored through the SGLang
server holding each arm's trained weights (weight sync per step).

## Holdout eval (n=8 per cell, unseen workload families per seed)

| seed | base | alpha=0 | alpha=0.5 | holdout families |
|---|---|---|---|---|
| 731 | 0.245 | 0.246 | 0.249 | matmul_small, vec_scale_relu |
| 732 | 0.287 | 0.255 | 0.217 | sum_reduce, vec_scale_relu |
| 733 | 0.248 | 0.253 | 0.231 | matmul_small, vec_scale_relu |

pass@1 = 1.000 in every cell; eval all_pass 72/72 episodes. Mean reward: base 0.260,
alpha=0 0.251, alpha=0.5 0.232. Training rewards: 240 steps, 99% nonzero, max 0.369.

## Traces

`kernel_traces_40step.jsonl` — 72 records (9 evals x 8), one JSON line per graded episode:
prompt, completion, extracted source, case, family, seed, full + proxy verdicts (with
errors), both wall-clock seconds (mean full 11.6s / proxy 11.2s — fixed torch/CUDA startup
dominates at these sizes), `proxy_pass_full_fail` (0/72), job id. `summary_40step.json`
holds the machine-readable rollup.

## Findings

- 40 steps of LoRA saturates correctness on these procedural families even for the base
  model (pass@1 1.0); mean_reward differences are seed noise, and alpha=0.5 (VCV) does not
  beat alpha=0 — the cheap proxy adds no measurable benefit at n=8, sizes <= 4096.
- proxy_pass_full_fail never occurred: the proxy (1 test + 1 benchmark) agreed with the
  full grid on all 72 eval episodes.
- Verifier wall time is ~11s regardless of grid size (startup-dominated), so the proxy
  saves work but ~0.4s per episode here.
