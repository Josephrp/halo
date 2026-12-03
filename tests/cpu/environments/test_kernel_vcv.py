"""The sequence-level verifier control variate math (pure python, no torch)."""

import pytest

from competition.kernel_vcv import sequence_vcv_advantages


@pytest.mark.cpu
def test_alpha_zero_is_leave_one_out_baseline():
    # LOO advantage is r - mean(others) = (G*r - sum)/(G-1): [1, -1] for rewards [1, 0].
    adv = sequence_vcv_advantages([1.0, 0.0, 0.5, 0.5], [9.0, 8.0, 7.0, 6.0], group_size=2, alpha=0.0)
    assert adv == pytest.approx([1.0, -1.0, 0.0, 0.0])


@pytest.mark.cpu
def test_proxy_subtracts_only_its_action_dependent_part():
    rewards = [1.0, 0.0]
    proxies = [0.8, 0.2]
    adv = sequence_vcv_advantages(rewards, proxies, group_size=2, alpha=1.0)
    assert adv[0] == pytest.approx(1.0 - (0.8 - 0.5))
    assert adv[1] == pytest.approx(-1.0 - (0.2 - 0.5))


@pytest.mark.cpu
def test_groups_are_independent_and_alpha_validated():
    adv = sequence_vcv_advantages([1.0, 1.0, 0.0, 0.0], [0.5] * 4, group_size=2, alpha=0.5)
    assert adv[0] == pytest.approx(adv[1]) == pytest.approx(1.0)
    assert adv[2] == pytest.approx(adv[3]) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="alpha"):
        sequence_vcv_advantages([1.0, 0.0], [0.0, 0.0], group_size=2, alpha=1.5)
    with pytest.raises(ValueError, match="complete groups"):
        sequence_vcv_advantages([1.0, 0.0, 0.5], [0.0, 0.0, 0.0], group_size=2, alpha=0.5)
    with pytest.raises(ValueError, match="sibling"):
        sequence_vcv_advantages([1.0], [0.0], group_size=1, alpha=0.5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
