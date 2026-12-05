# Research notes: why the toy eval saturated, and what the field does instead

## Findings (Dec 2026)

1. **Memorization is the core risk, and it's documented.** RLVR/GRPO literature (Zhao et al.
   2025b; Yue et al. 2025, cited in the GRPO-generalization survey) shows GRPO mostly
   *amplifies solutions already present in pretraining data*. GPU-Mode `reference-kernels`
   has been public since 2024 and Qwen3-4B has seen it — so training and evaluating on the
   same public problems measures recall. The Halo judges check exact *and near* duplicates
   and test on fresh items, so we must generate fresh problem instances regardless.
2. **Our toy problems saturated for the same reason.** 5 elementwise families at sizes
   ≤ 4096: base model pass@1 = 1.00 (72/72). No headroom.
3. **What strong kernel-RL looks like (Kevin-32B, Baronio et al. 2025):** execution-feedback
   RL on QwQ-32B took pure-CUDA correctness 56% → 82% (best@16) and mean speedup 0.53× →
   1.10× vs eager. Two lessons: (a) the headroom is real when problems are hard enough that
   the base model sits around 50–60%; (b) multi-turn execution feedback (run → read
   error/timing → fix) beats single-turn. Our env is single-turn; adding a 2-turn
   "run and fix" mode is a concrete upgrade.
4. **Verifier infrastructure:** GPU-Mode itself runs "pretty much every kernel eval or
   leaderboard" on **Modal** sandboxes. KernelBench's toolkit evaluates via Modal too, and
   defines `fast_p` = fraction correct AND speedup > p — a better metric than pass@1 for us.
   Moving our verifier from the local sandbox to Modal Sandboxes fixes the RLIMIT_AS /
   VA-reservation fragility we hit on Blackwell, isolates untrusted code properly, and
   counts toward the `modal` partner track.
5. **Judge models via token providers:** recent kernel-RL work uses rule-based checks plus a
   large LLM judge (e.g., Qwen3-235B) to prevent reward hacking. We can call a frontier
   judge via **OpenRouter** or **Nebius Token Factory** (both sponsor token providers, $5M
   credit pool) inside the reward path — e.g., score kernel *quality/style/robustness* or
   adjudicate borderline correctness — disclosed under `openrouter` / `nebius`.
6. **White Circle judge API:** Halo ships a White Circle API reward (named-policy items,
   `wc-` key, `examples/grpo/online/whitecircle/...`). Using it for an LLM-judged component
   of the reward counts toward the `white-circle` partner track.

## Concrete improvements (ranked)

1. **Anti-memorization problem generation (foundation).** Derive problem *specs* from real
   GPU-Mode `glory` tasks (or write our own in that schema), then mint fresh instances:
   randomized shapes (up to 2^24), dtypes, seeds, tolerances, operator parameterizations.
   Train and holdout = disjoint generated instances; whole spec-families held out. License:
   attribution + Attachment A notice + `builds_on` if derived from reference-kernels;
   fully clean if self-written.
2. **Metric: fast_p, not pass@1.** Report fraction of holdout problems that are correct
   AND beat the reference by > p (p ∈ {1.0, 1.5, 2.0}); pass@1 only as a sanity column.
   At real sizes the base model will not saturate, so fast_p is the discriminative number.
3. **Two-turn "run-and-fix" episodes.** Turn 1: model writes kernel; we run the proxy
   verifier and return the verdict/error/timing as a tool result; turn 2: model fixes it.
   Mirrors Kevin-32B's execution feedback; our env already supports tool turns.
4. **Modal Sandboxes as the verifier backend** for training-time grading (and optionally
   eval), replacing the local sandbox; fixes isolation + the 32GB VA issue; `modal` track.
5. **Hybrid reward:** execution reward (pass + speedup, capped) + small weight on an
   LLM-judge score via OpenRouter/Nebius (or White Circle API) for robustness/style —
   with the judge prompt and model version pinned in traces. `openrouter`/`nebius`/
   `white-circle` tracks.
6. **Keep VCV but make the proxy meaningful:** at Popcorn-scale grids the full verifier
   takes minutes and the proxy (1 test + 1 bench) seconds — that's where α>0 can actually
   reduce wall time per step. Measure step_time with/without.
7. **Scale + persistence:** 200–300 steps, gens=4, `--upload-repo-prefix` on, base eval
   per seed, 3 seeds; report all seeds.

## Cost model

Training on rtx-pro-6000 ×2 ($2.75/hr each) ~8–9h ≈ $48 per full 3-seed run. Modal/verifier
and judge-API calls go against sponsor credits, not HF credits.
