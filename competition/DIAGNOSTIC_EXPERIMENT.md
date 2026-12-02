# Diagnostic verifier control variate experiment

**Status:** source scaffold only. No Halo image test, model rollout, training run, or measured gain has completed.

The one research path is a sparse, executable verifier control variate for post-training. The simulator presents
public priors and telemetry likelihoods for one hidden distributed training fault. The model chooses opaque probe
or commit IDs. A commit applies the listed intervention. The private fault and probe readings are sampled separately
from the public case and never enter the model conversation. Strict recovery is the terminal objective. The
pre-action verifier computes approximate action values from the public case and observed evidence; those values
are auxiliary, not reward labels.

`diagnostic_world.py` generates the cases and transitions. `diagnostic_environment.py` adapts them to Halo's
multi-turn rollout contract and records the proxy menu before each action. `diagnostic_baseline.yaml` is a stock
GRPO smoke configuration, not yet the matched baseline for the proposed estimator. `verifier_control_variate.py`
contains the differentiable one-decision loss; it is not connected to the trainer yet.

The estimator requires fresh on-policy samples from the same full-support distribution used for the candidate
probabilities. A leave-one-out baseline must exclude the sampled episode. The proxy is fixed from information
available before the action and has value zero off its sparse token menu. For each eligible decision, the negative
surrogate is `-[(R-b-alpha*(q(a)-stopgrad(E_pi q)))*log pi(a) + alpha*E_pi q]`. The analytic expectation term restores
the action-dependent subtraction. No claim of unbiasedness is made for stale, filtered, clipped, normalized, or
reward-masked variants without separate analysis.

The next gates, in order, are:

1. In the Halo Hopper or Blackwell image on cloud compute, run Ruff, the conventions suite, and the two new CPU
   tests. Fix failures before a GPU job.
2. Generate train cases and disjoint held-out cases inside the cloud image with
   `python -m competition.generate_diagnostic_data --output competition/data/diagnostic_train.jsonl --split train --count 512`
   and the same command using `diagnostic_holdout.jsonl`, `--split holdout`, `--count 128`.
3. Serve Qwen3-4B-Instruct-2507 from a separate cloud GPU, run a short stock Halo smoke rollout, and evaluate
   the untouched base model on the held-out cases. Check exact action format, token IDs, loss masks, and the
   fraction of recoverable cases before spending a full training budget.
4. Connect the corrected loss to Halo with a fixed normalizer and leave-one-out baseline. Check the sampled-token
   identity and probabilities under temperature 1, and compare alpha=0 with alpha>0 under the same policy,
   cases, server, GPU, and seed. Calibrate alpha on independent training batches only.
5. Continue only if gradient variance drops materially with acceptable end-to-end overhead and held-out strict
   recovery improves after a matched budget. Report uncertainty and any regression. The toy workbench results
   do not count toward this gate.

The task is synthetic. A convincing competition result will also need evidence that learned diagnosis transfers
beyond these generated cases, plus public training/evaluation data and a publicly downloadable model by the cutoff.

Action-dependent control variates are established research, including
[trajectory-wise policy-gradient control variates](https://arxiv.org/abs/1908.03263) and the 2026
[ABC method for verifiable rewards](https://arxiv.org/abs/2609.36058). The claim to test here is whether a
cheap executable verifier proxy reduces variance and improves a Halo-trained language agent in this task.
