# Diagnostic verifier control variate experiment

## Matched cloud pilot, 2026-12-03

The corrected 20-step pilot ran on a Hugging Face H200 trainer and separate H200 SGLang server. Both RL arms started from the same 200-step SFT warm-start, used seed 731, the same generated training cases, and the same 128 held-out cases. Greedy one-token action decoding yielded 56/128 strict recoveries for the warm-start, 54/128 for `alpha=0`, and 59/128 for `alpha=0.5`. The two RL checkpoints each made one invalid action. Trainer Job `6b1138df2568543f63df25cd` completed; server Job `6b1138df2568543f63df25ca` was canceled after evaluation. No Jobs remained running.

Across the 20 logged rounds in each arm, `alpha=0` had 7 zero-gradient rounds, mean reward 0.3625, and mean degenerate-group fraction 0.35. `alpha=0.5` had 9 zero-gradient rounds, mean reward 0.425, and mean degenerate-group fraction 0.45. The sampler importance ratio reached 3.0 and 2.868 respectively, so the practical update is not a clean on-policy variance measurement. The observed five-case gain is too small and noisy to claim that the control variate works. Replicate across seeds and collect paired per-case outcomes before scaling.

**Status (Dec 2):** the scaffold passed Ruff and its targeted tests in Halo's Hopper image. The full conventions
suite passed after the one-token trainer extension (771 passed, four skipped, 4150 subtests); the SFT generator's
targeted conventions and tests passed separately (21 passed, 28 subtests). A one-step stock environmental-GRPO
smoke run on two Hugging Face H200 Jobs exercised
Qwen3-4B-Instruct-2507, four diagnostic rollouts, a trainer update, and cross-job SGLang weight sync. The custom
one-token trainer also completed an alpha=0 step, but its four episodes all failed and gave zero gradient. A
warm-started alpha=0.5 smoke subsequently completed one update with four rollouts, reward 0.5, no untrainable
rows, and nonzero gradient. These are integration checks, not a measured VCV gain. A 200-step
verifier-demonstration SFT warm-start scored 57/128
strict recoveries (44.5%) on held-out cases, versus 22/128 (17.2%) for the untouched model under the earlier
one-token evaluation. No matched RL held-out comparison is complete.

The one research path is a sparse, executable verifier control variate for post-training. The simulator presents
public priors and telemetry likelihoods for one hidden distributed training fault. The model chooses opaque probe
or commit IDs. A commit applies the listed intervention. The private fault and probe readings are sampled separately
from the public case and never enter the model conversation. Strict recovery is the terminal objective. The
pre-action verifier computes approximate action values from the public case and observed evidence; those values
are auxiliary, not reward labels.

`diagnostic_world.py` generates the cases and transitions. `diagnostic_environment.py` adapts them to Halo's
multi-turn rollout contract and records the proxy menu before each action. `diagnostic_baseline.yaml` is a stock
GRPO smoke configuration, not yet the matched baseline for the proposed estimator. `verifier_control_variate.py`
contains the differentiable one-decision loss. `vcv_trainer.py` connects it to a one-token action run through
Halo's rollout and weight-sync path; both alpha=0 and alpha=0.5 passed one-step GPU integration checks.

The estimator requires fresh on-policy samples from the same full-support distribution used for the candidate
probabilities. A leave-one-out baseline must exclude the sampled episode. The proxy is fixed from information
available before the action and has value zero off its sparse token menu. For each eligible decision, the negative
surrogate is `-[(R-b-alpha*(q(a)-stopgrad(E_pi q)))*log pi(a) + alpha*E_pi q]`. The analytic expectation term restores
the action-dependent subtraction. No claim of unbiasedness is made for stale, filtered, clipped, normalized, or
reward-masked variants without separate analysis.

The next gates, in order, are:

1. Run the full Halo conventions suite after the one-token trainer extension. This passed with 771 tests and four
   skips; the SFT generator's targeted CPU gate also passed.
2. Generate train cases and disjoint held-out cases inside the cloud image with
   `python -m competition.generate_diagnostic_data --output competition/data/diagnostic_train.jsonl --split train --count 512`
   and the same command using `diagnostic_holdout.jsonl`, `--split holdout`, `--count 128`.
3. Warm-start the policy from verifier-generated demonstrations. A 200-step warm-start passed this gate with
   57/128 strict recoveries and zero invalid actions on held-out cases. The untouched model scored 22/128 strict
   recoveries (17.2%) on held-out cases with one-token greedy decoding; a greedy public-proxy policy scored 70/128
   (54.7%) on the same cases. A prior-only commit scored 34/128 (26.6%). The gap is headroom, not a forecast of
   further model learning. The one-token alpha=0 smoke had four failures, so that group could not train. The SFT
   probe's adapter was ephemeral to its Job and must be recreated or persisted for matched RL trials.
4. Compare the corrected loss at alpha=0 with alpha>0 from the same warm-start policy, cases, server, GPU and
   seed. Check the sampled-token identity, the served sampling probabilities under temperature 1, and the
   fraction of valid training rows. Calibrate alpha on independent training batches only.
5. Continue only if gradient variance drops materially with acceptable end-to-end overhead and held-out strict
   recovery improves after a matched budget. Report uncertainty and any regression. The toy workbench results
   do not count toward this gate.

The task is synthetic. A convincing competition result will also need evidence that learned diagnosis transfers
beyond these generated cases, plus public training/evaluation data and a publicly downloadable model by the cutoff.

Cloud evidence: the successful stock one-step trainer was Hugging Face Job `6b1055522568543f63dd665a`; its paired
SGLang server was Job `6b1053c3219d723235d47613`. The initial trainer attempt `6b1054df2568543f63dd6549`
failed at template validation because `rollout_thinking: false` is unsupported by the Instruct-2507 template; the
config now uses `true`. The one-token alpha=0 trainer with trainable cut-token rows was Job
`6b10596b2568543f63dd6f11`, and the untouched-model held-out evaluation was Job `6b105a2e2568543f63dd709c`.
The full post-extension conventions suite was Job `6b105ad1219d723235d486c8`. The successful 200-step SFT and
held-out evaluation was Job `6b105d12219d723235d48c56`. The warm-started alpha=0.5 one-step trainer was Job
`6b105f30219d723235d490b2`, paired with SGLang server Job `6b105f2f219d723235d490af`; the server was
canceled after the trainer completed. The warm-start was rebuilt in that trainer Job because the Jobs-only token
cannot write to a persistent Storage Bucket.

Action-dependent control variates are established research, including
[trajectory-wise policy-gradient control variates](https://arxiv.org/abs/1908.03263) and the 2026
[ABC method for verifiable rewards](https://arxiv.org/abs/2609.36058). The claim to test here is whether a
cheap executable verifier proxy reduces variance and improves a Halo-trained language agent in this task.
