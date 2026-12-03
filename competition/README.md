# Hidden-fault diagnosis with verifier-guided RL

- **Goal:** train Qwen3-4B-Instruct-2507 to diagnose hidden training faults from observations and choose useful probes or a corrective action.
- **One research question:** does a cheap executable verifier control variate make Halo's policy-gradient training more effective than the same run without it?
- **Current evidence:** the SFT warm-start and one-step RL integration checks are recorded in [DIAGNOSTIC_EXPERIMENT.md](DIAGNOSTIC_EXPERIMENT.md). A VCV improvement has not been measured yet.
- **Next experiment:** run matched `alpha=0` and `alpha>0` RL trials from the same warm-start, with the same cases, seed, compute budget, and held-out evaluation. Record learning curves, gradient variance, overhead, and strict recovery.
- **Cloud pilot:** `competition/launch_matched_cloud.py` rebuilds one warm-start and runs 20 steps each at `alpha=0` and `alpha=0.5`, then scores both on 128 held-out cases. This is an early decision gate, not the final repeated comparison.
- **Biggest research gap:** the current task is synthetic. Add realistic fault cases and a disjoint transfer evaluation before claiming broader diagnostic ability.
- **Team workflow:** start from this private copy's `work` branch, use separate branches for parallel changes, keep data and checkpoints out of Git, and publish only during the final submission process. The lead coordinates the comparison and writeup.

Start with [DIAGNOSTIC_EXPERIMENT.md](DIAGNOSTIC_EXPERIMENT.md) for method, measurements, caveats, and cloud Job IDs. The task and trainer live in `competition/diagnostic_world.py`, `competition/diagnostic_environment.py`, `competition/verifier_control_variate.py`, and `competition/vcv_trainer.py`.
