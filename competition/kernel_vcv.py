"""Sequence-level verifier control variate for full-completion kernel generations.

One sampled action is one whole kernel. Within a group of ``group_size`` sibling
generations from the same prompt, the advantage is
``R - leave_one_out_baseline - alpha * (q - mean_group_q)`` where ``q`` is the cheap
pre-commit proxy recorded by the kernel environment. ``alpha=0`` is plain GRPO with a
leave-one-out baseline; ``alpha>0`` subtracts the proxy's action-dependent part.
Pure stdlib so it is testable on a host without torch.
"""

from __future__ import annotations


def sequence_vcv_advantages(
    rewards: list[float],
    proxies: list[float],
    group_size: int,
    alpha: float,
) -> list[float]:
    """Per-episode advantages for a batch of complete groups of sibling generations."""
    if group_size < 2:
        raise ValueError("a control variate needs at least two sibling generations per group")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if len(rewards) != len(proxies) or len(rewards) % group_size:
        raise ValueError("rewards and proxies must align and hold complete groups")
    advantages = []
    for start in range(0, len(rewards), group_size):
        group_r = rewards[start : start + group_size]
        group_q = proxies[start : start + group_size]
        total_r = sum(group_r)
        q_mean = sum(group_q) / group_size
        for r, q in zip(group_r, group_q, strict=True):
            # (G*r - sum)/(G-1) is exactly r - mean(others): the leave-one-out advantage.
            advantages.append((group_size * r - total_r) / (group_size - 1) - alpha * (q - q_mean))
    return advantages
