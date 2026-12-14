"""Environmental GRPO on kernel cases with a sequence-level verifier control variate.

Keeps Halo's rollout and weight-sync path; replaces only the train loss. The batch's
per-row advantage comes from competition.ziburu_large_bit_lib.sequence_vcv_advantages, using the
environment's full-grid reward and its cheap pre-commit proxy q. The loss is the
per-completion summed log-probability weighted by that advantage, normalized by the
number of trainable rows.
"""

import os

import torch

from competition.ziburu_large_bit_lib import sequence_vcv_advantages
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer


class ZiburuLargeBitTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """One row is one kernel generation; the normalizer is the row count, so episode length cannot rescale it."""

    def __init__(self, *args, **kwargs):
        self.vcv_alpha = float(os.environ.get("VCV_ALPHA", "0"))
        if not 0 <= self.vcv_alpha <= 1:
            raise ValueError("VCV_ALPHA must be in [0, 1]")
        super().__init__(*args, **kwargs)
        if not self.async_config.train_on_sampled_tokens:
            raise ValueError("kernel VCV needs train_on_sampled_tokens: true")
        if self.args.scale_rewards != "none" or self.num_generations < 2:
            raise ValueError("kernel VCV needs unscaled rewards and at least two sibling generations")
        if self._prefetch_enabled or self.num_iterations != 1:
            raise ValueError("kernel VCV needs fresh on-policy rollouts and one update per round")

    def _build_training_tensors(self, rollout_results, device, mode, num_padding, reasoning_tokens):
        batch = super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)
        if mode != "train":
            return batch
        group_size = self.num_generations
        if len(rollout_results) % group_size or not all(r.counts_toward_baseline for r in rollout_results):
            raise ValueError("kernel VCV needs complete groups of valid sibling episodes")
        rewards = [float(r.total_reward) for r in rollout_results]
        proxies = [float(r.trajectory.info.get("kernel_proxy_q", 0.0)) for r in rollout_results]
        advantages = sequence_vcv_advantages(rewards, proxies, group_size, self.vcv_alpha)
        rows = batch["completion_ids"].shape[0]
        if len(advantages) > rows:
            raise ValueError("kernel VCV advantage rows exceed the batch rows")
        padding = rows - len(advantages)
        advantages.extend([0.0] * padding)
        batch["vcv_advantage"] = torch.tensor(advantages, dtype=torch.float32, device=device)
        batch["vcv_scale"] = torch.full((rows,), 1.0 / len(rollout_results), device=device)
        return batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training or "vcv_advantage" not in inputs:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"].bool()
        tool_mask = inputs.get("tool_mask")
        row_mask = completion_mask.any(dim=1)
        if tool_mask is not None:
            row_mask = row_mask & tool_mask.bool().any(dim=1)
        width = completion_ids.shape[1]
        # Score the generated kernel, so the forward must see prompt AND completion: the kept
        # logits at the last prompt position and after predict the completion tokens.
        input_ids = torch.cat([inputs["prompt_ids"], completion_ids], dim=1)
        attention_mask = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], dim=1)
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=width + 1,
            use_cache=False,
        ).logits[:, :-1].float()
        logps = torch.log_softmax(logits, dim=-1)
        token_logps = logps.gather(2, completion_ids.unsqueeze(-1)).squeeze(-1)
        row_logp = (token_logps * completion_mask).sum(dim=1)
        per_row = -inputs["vcv_advantage"] * row_logp
        loss = (per_row * inputs["vcv_scale"] * row_mask).sum()
        return (loss, {"logits": logits}) if return_outputs else loss
