# Hidden-fault diagnosis with verifier-guided RL

- **Goal:** train Qwen3-4B-Instruct-2507 to diagnose hidden training faults from observations and choose useful probes or a corrective action.
- **One research question:** does a cheap executable verifier control variate make Halo's policy-gradient training more effective than the same run without it?
- **Current evidence:** the first matched 20-step cloud pilot scored 56/128 for the warm-start, 54/128 for `alpha=0`, and 59/128 for `alpha=0.5` on deterministic greedy held-out evaluation. The five-case difference is a pilot signal, not a demonstrated VCV improvement. Details are in [DIAGNOSTIC_EXPERIMENT.md](DIAGNOSTIC_EXPERIMENT.md).
- **Next experiment:** repeat matched `alpha=0` and `alpha=0.5` trials across training seeds from the same per-seed warm-start, with the same cases and compute budget. Record paired per-case outcomes, learning curves, gradient variance, overhead, and strict recovery.
- **Cloud launcher:** `competition/launch_matched_cloud.py --seed 731 --steps 20` builds one warm-start and runs both RL arms, then scores both on 128 held-out cases. The seed and step count are configurable for replication.
- **Biggest research gap:** the current task is synthetic. Add realistic fault cases and a disjoint transfer evaluation before claiming broader diagnostic ability.
- **Team workflow:** start from this private copy's `work` branch, use separate branches for parallel changes, keep data and checkpoints out of Git, and publish only during the final submission process. The lead coordinates the comparison and writeup.

Start with [DIAGNOSTIC_EXPERIMENT.md](DIAGNOSTIC_EXPERIMENT.md) for method, measurements, caveats, and cloud Job IDs. The task and trainer live in `competition/diagnostic_world.py`, `competition/diagnostic_environment.py`, `competition/verifier_control_variate.py`, and `competition/vcv_trainer.py`.

# Kernel-RL and weight-space tracks (Dec 4 plans)

- [TRACK1_KERNEL_RL_PLAN.md](TRACK1_KERNEL_RL_PLAN.md) — verified-bootstrapped kernel RL on procedurally generated GPU-kernel tasks: teacher outputs are graded in the sandbox (full + proxy verifier) before becoming SFT data or verifier-calibration data; then SFT + short GRPO with run_fix, dense reward, harder held-out families, 3 matched seeds. Full pipeline, budget ($), tests, submission fields.
- [TRACK2_WEIGHT_SPACE_PLAN.md](TRACK2_WEIGHT_SPACE_PLAN.md) — separate novelty track: synthesize-then-train weight-space edits / quantization configs (LittleBit-style) with a license gate, verified-config dataset, and a minutes-long judge-rerunnable eval (perplexity + memory + latency vs base).
