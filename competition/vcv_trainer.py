"""One-token environmental GRPO with an executable verifier control variate.

This experimental trainer intentionally uses one sampled token as each action. Its
normalizer is fixed by the number of episodes and the environment horizon, so
choosing an early commit cannot change the denominator of the policy gradient.
"""

import os

import torch

from competition.verifier_control_variate import verifier_cv_loss
from halo.trainers.grpo.environmental.trainer import DistributedAsyncEnvironmentalGRPOTrainer

ACTION_IDS = "ABCDEFGHIJ"


class VCVTrainer(DistributedAsyncEnvironmentalGRPOTrainer):
    """Keep Halo's rollout and synchronization path; replace only the train loss."""

    def __init__(self, *args, **kwargs):
        self.vcv_alpha = float(os.environ.get("VCV_ALPHA", "0"))
        if not 0 <= self.vcv_alpha <= 1:
            raise ValueError("VCV_ALPHA must be in [0, 1]")
        super().__init__(*args, **kwargs)
        if self.async_config.rollout_max_tokens != 1 or not self.async_config.train_on_sampled_tokens:
            raise ValueError("VCV needs one sampled token per action and train_on_sampled_tokens: true")
        if self.args.scale_rewards != "none" or self.num_generations < 2:
            raise ValueError("VCV needs unscaled rewards and at least two sibling rollouts")
        if self._prefetch_enabled or self.num_iterations != 1:
            raise ValueError("VCV needs fresh on-policy rollouts and one update per round")
        ids = [self._tokenizer.encode(letter, add_special_tokens=False) for letter in ACTION_IDS]
        if any(len(tokens) != 1 for tokens in ids) or len({tokens[0] for tokens in ids}) != len(ids):
            raise ValueError("each action letter must encode as one unique token")
        self._vcv_token_ids = torch.tensor([tokens[0] for tokens in ids], dtype=torch.long)

    def _build_training_tensors(self, rollout_results, device, mode, num_padding, reasoning_tokens):
        batch = super()._build_training_tensors(rollout_results, device, mode, num_padding, reasoning_tokens)
        if mode != "train":
            return batch
        group_size = self.num_generations
        if len(rollout_results) % group_size or not all(r.counts_toward_baseline for r in rollout_results):
            raise ValueError("VCV needs complete groups of valid sibling episodes")

        rewards = [float(result.total_reward) for result in rollout_results]
        leave_one_out = []
        for start in range(0, len(rewards), group_size):
            group = rewards[start : start + group_size]
            leave_one_out.extend((group_size * reward - sum(group)) / (group_size - 1) for reward in group)

        q_rows, advantage_rows = [], []
        for result, advantage in zip(rollout_results, leave_one_out, strict=True):
            trajectory = result.trajectory
            if trajectory is None:
                raise ValueError("VCV needs a trajectory for every rollout")
            by_turn = {entry["assistant_turn"]: entry for entry in trajectory.info["vcv_proxy"]}
            turn = 0
            for message in trajectory.messages:
                if message.role != "assistant":
                    continue
                turn += 1
                if not message.token_ids:
                    continue
                if len(message.token_ids) != 1:
                    raise ValueError("VCV received an assistant turn with more than one sampled token")
                vector = [0.0] * len(ACTION_IDS)
                proxy = by_turn.get(turn)
                if proxy is not None:
                    for action_id, value in zip(proxy["ids"], proxy["q"], strict=True):
                        vector[ACTION_IDS.index(action_id)] = value
                q_rows.append(vector)
                advantage_rows.append(advantage)

        rows = batch["completion_ids"].shape[0]
        if len(q_rows) > rows:
            raise ValueError("VCV proxy rows exceed Halo's scored rows")
        padding = rows - len(q_rows)
        q_rows.extend([[0.0] * len(ACTION_IDS) for _ in range(padding)])
        advantage_rows.extend([0.0] * padding)
        batch["vcv_q"] = torch.tensor(q_rows, dtype=torch.float32, device=device)
        batch["vcv_advantage"] = torch.tensor(advantage_rows, dtype=torch.float32, device=device)
        batch["vcv_scale"] = torch.full(
            (rows,), 1.0 / (len(rollout_results) * self._rollout_env.max_turns), device=device
        )
        return batch

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not model.training:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        if inputs["completion_ids"].shape[1] != 1:
            raise ValueError("VCV loss needs one completion token per row")
        ids = self._vcv_token_ids.to(inputs["prompt_ids"].device)
        logits = model(
            input_ids=inputs["prompt_ids"],
            attention_mask=inputs["prompt_mask"],
            logits_to_keep=1,
            use_cache=False,
        ).logits[:, -1].float()
        logps = torch.log_softmax(logits, dim=-1)
        sampled_ids = inputs["completion_ids"][:, 0]
        sampled_logps = logps.gather(1, sampled_ids[:, None]).squeeze(1)
        candidate_ids = ids.expand(len(sampled_ids), -1)
        candidate_logps = logps.gather(1, candidate_ids)
        per_row = verifier_cv_loss(
            sampled_logps,
            candidate_logps,
            sampled_ids,
            candidate_ids,
            inputs["vcv_q"],
            inputs["vcv_advantage"],
            torch.zeros_like(inputs["vcv_advantage"]),
            alpha=self.vcv_alpha,
        )
        mask = inputs["completion_mask"][:, 0].bool() & inputs["tool_mask"][:, 0].bool()
        loss = (per_row * inputs["vcv_scale"] * mask).sum()
        return (loss, {"logits": logits}) if return_outputs else loss
