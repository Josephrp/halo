"""A sparse, corrected verifier control variate for one on-policy token decision."""

import torch


def verifier_cv_loss(
    sampled_logps: torch.Tensor,
    candidate_logps: torch.Tensor,
    sampled_ids: torch.Tensor,
    candidate_ids: torch.Tensor,
    proxy_values: torch.Tensor,
    returns: torch.Tensor,
    baselines: torch.Tensor,
    *,
    alpha: float,
) -> torch.Tensor:
    """Per-decision negative policy-gradient surrogate; average under a fixed, action-independent normalizer.

    Candidate probabilities are from the full sampling distribution. ``proxy_values`` and ``baselines`` are
    pre-action, detached data; an off-menu sampled token has proxy value zero. The analytic expectation term
    restores the action-dependent subtraction in expectation. The caller must use fresh on-policy samples.
    """
    if sampled_logps.ndim != 1 or candidate_logps.ndim != 2:
        raise ValueError("sampled log-probs must be [N] and candidate log-probs [N,K]")
    if candidate_logps.shape != candidate_ids.shape or candidate_logps.shape != proxy_values.shape:
        raise ValueError("candidate log-probs, ids, and proxy values must have the same shape")
    if any(value.shape != sampled_logps.shape for value in (sampled_ids, returns, baselines)):
        raise ValueError("sampled ids, returns, and baselines must have shape [N]")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

    valid = candidate_ids >= 0
    duplicate = valid.unsqueeze(-1) & valid.unsqueeze(-2) & (
        candidate_ids.unsqueeze(-1) == candidate_ids.unsqueeze(-2)
    )
    diagonal = torch.eye(candidate_ids.shape[-1], dtype=torch.bool, device=candidate_ids.device)
    if (duplicate & ~diagonal).any():
        raise ValueError("candidate IDs must be unique at a decision")
    q = torch.where(valid, proxy_values.detach(), 0.0)
    logps = candidate_logps.masked_fill(~valid, -torch.inf)
    expected_proxy = (logps.exp() * q).sum(dim=-1)
    sampled_match = valid & (candidate_ids == sampled_ids.unsqueeze(-1))
    sampled_proxy = (q * sampled_match).sum(dim=-1)
    advantage = (returns.detach() - baselines.detach() - alpha * (sampled_proxy - expected_proxy.detach()))
    return -(advantage * sampled_logps + alpha * expected_proxy)
