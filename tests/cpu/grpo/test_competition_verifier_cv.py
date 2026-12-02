"""Exact finite-support gradient checks for the verifier control variate."""

import pytest
import torch

from competition.verifier_control_variate import verifier_cv_loss


@pytest.mark.cpu
def test_sparse_verifier_cv_has_the_unmodified_expected_gradient():
    logits = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64)
    rewards = torch.tensor([0.1, 0.9, 0.3], dtype=torch.float64)
    probabilities = logits.softmax(dim=0)
    expected_gradient = probabilities * (rewards - (probabilities * rewards).sum())
    candidates = torch.tensor([[0, 2]], dtype=torch.int64)
    proxy = torch.tensor([[0.7, 0.2]], dtype=torch.float64)

    for alpha in (0.0, 0.6, 1.0):
        mean_gradient = torch.zeros_like(logits)
        for sampled in range(3):
            current = logits.clone().requires_grad_()
            logps = current.log_softmax(dim=0)
            loss = verifier_cv_loss(
                logps[sampled].view(1),
                logps[candidates],
                torch.tensor([sampled]),
                candidates,
                proxy,
                rewards[sampled].view(1),
                torch.tensor([0.4], dtype=torch.float64),
                alpha=alpha,
            ).sum()
            (gradient,) = torch.autograd.grad(loss, current)
            mean_gradient -= probabilities[sampled] * gradient
        torch.testing.assert_close(mean_gradient, expected_gradient, atol=1e-12, rtol=1e-12)


@pytest.mark.cpu
def test_verifier_cv_rejects_duplicate_candidates():
    with pytest.raises(ValueError, match="unique"):
        verifier_cv_loss(
            torch.tensor([-1.0]),
            torch.tensor([[-1.0, -1.0]]),
            torch.tensor([1]),
            torch.tensor([[1, 1]]),
            torch.tensor([[0.1, 0.2]]),
            torch.tensor([1.0]),
            torch.tensor([0.0]),
            alpha=0.5,
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
