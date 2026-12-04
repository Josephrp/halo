# Full training + assessment run plan (verifiable, cost-spread)

Branch: `ft-hf-kernel-rl`. Everything below runs on Halo via HF Jobs, with eval/teacher
work pushed to sponsor token providers so HF credits only pay for training GPU time.

## 1. Cost spreading across providers (implemented)

| Workload | Provider | HF Jobs cost |
|---|---|---|
| Training (GRPO+VCV, LoRA) | HF Jobs rtx-pro-6000 ×2 (trainer + SGLang rollout) | ~$2.75/hr × 2, only while training |
| Holdout eval inference | OpenRouter / Nebius (`--eval-provider`) | $0 (per-token sponsor credits) |
| Eval grading | rides the trainer GPU in-job (sandbox verifier) | $0 extra |
| Batch grading / data prep | Modal (`competition/modal_grade.py`) | $0 HF |
| Teacher / prompt diversity / bug injection | OpenRouter / Nebius (`competition/api_providers.py`) | $0 HF |

Cost guards already in the launcher: server auto-cancels on trainer exit (trap),
arch/image and flavor pre-flight, `bash -n` on the rendered bootstrap, cheapest viable
flavor enforced. Queue time is free, so waiting for rtx-pro-6000 costs nothing.

## 2. Cheapest real (non-saturated) run — pilot gate

Generator is now kernelgen2 by default (`--generator kernelgen2`): fresh randomized
instances from real workload specs (softmax/layernorm/gelu/matmul/attention/reduce),
whole families held out. These are big enough that the base model should NOT saturate.

Pilot command:

    python -m competition.launch_kernel_cloud --seeds 731 --steps 30 --train 24 --holdout 6 \
      --gens 4 --batch 4 --base-eval --upload-repo-prefix MagellaX/halo-kernel-vcv \
      --eval-provider openrouter \
      --trainer-flavor rtx-pro-6000 --server-flavor rtx-pro-6000 \
      --trainer-image public.ecr.aws/whitecircle/halo:blackwell-1.3.0

Est. ~45–70 min → ~$4–6. Gate to proceed: base pass@1 < 1.0 on the 6 held-out instances
(not saturated), train reward nonzero, and α=0 vs α=0.5 differ beyond seed noise on
fast_p@1.0+ (summarize with `python -m competition.summarize_traces`).

## 3. Full verifiable run (if the gate passes)

    python -m competition.launch_kernel_cloud --seeds 731,732,733 --steps 150 --train 48 --holdout 8 \
      --gens 4 --batch 4 --base-eval --upload-repo-prefix MagellaX/halo-kernel-vcv \
      --eval-provider openrouter \
      --trainer-flavor rtx-pro-6000 --server-flavor rtx-pro-6000 \
      --trainer-image public.ecr.aws/whitecircle/halo:blackwell-1.3.0

- 3 seeds × 2 arms (α=0, α=0.5) × 150 steps; per-seed base eval, per-arm holdout eval,
  per-arm LoRA upload (`-s<seed>-a<alpha>`), all episodes traced (KERNEL_TRACE with
  prompt/code/verdicts/timings/provider request ids/job id).
- Est. ~4–6 h → ~$25–35 HF credits; eval/teacher on sponsor credits.
- Verifiable artifacts: per-arm HF model repos, traces JSONL, `summary_40step`-style
  rollup via summarize_traces, judge-facing eval = one GPU-free command
  (`python -m competition.eval_kernel_api --provider openrouter ...`) runnable by judges
  against base and trained model ids.

## 4. Optional second arm: run-and-fix (run_fix: true)

Two-turn episodes: proxy verdict returned as feedback, full grid grades the final turn.
Doubles rollout+grading cost, so run it as a separate single-seed pilot after the main
run if budget remains; it is where the VCV proxy should matter most.

## 5. Submission packaging

- Merge best arm's LoRA into one public HF model repo; card carries base-model license +
  Attachment A notice if reference-kernels material was used; `builds_on` lists reused work.
- `partner_tracks`: openrouter, nebius (eval/teacher), modal (if grading used) — with
  request counts from traces.
- `run.command`: the pilot/full command above (reproducible from clean checkout).

## 6. Provider keys, budgets, and compliance (added Dec 4)

- Keys live only in the session scratchpad (`openrouter.env`, `nebius.env`, `modal.env`,
  chmod 600) — never in the repo. Validated: OpenRouter free route returns request ids at
  $0 cost (reasoning-fallback handled); Nebius lists 25 models; Modal token stored.
- **Budget cap: $100 per provider**, tracked in the scratchpad `budgets.json`
  (hf_jobs_usd ≈ $42 so far; openrouter/nebius/modal start at $0). Eval via
  `--eval-provider openrouter --eval-api-model <qwen3-4b route>` costs pennies per run
  (6–8 prompts × ≤2k tokens); teacher/data-gen on Nebius free tier where possible.
- **Model cards**: every uploaded arm repo gets a card stating base model + license
  (Qwen3-4B-Instruct-2507 license), that it was produced for the White Circle Halo
  Competition, the exact training command/seed/α, eval numbers, and — if any
  reference-kernels material was used — the Researcher Reciprocity License + Attachment A
  notice and `builds_on` attribution. Final merged model repo gets the same card plus
  the judge-facing eval command.
