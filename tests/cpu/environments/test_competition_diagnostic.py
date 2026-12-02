"""The diagnostic task keeps the verifier auxiliary and grades actual terminal recovery."""

import json

import pytest

from competition.diagnostic_environment import DiagnosticEnvironment
from competition.diagnostic_world import DiagnosticEnv, candidate_proxy


@pytest.mark.cpu
def test_diagnostic_rollout_uses_preaction_proxy_and_hides_private_draw():
    world = DiagnosticEnv(3, "train", horizon=4)
    prompt = json.dumps(world.observation(), sort_keys=True, separators=(",", ":"))
    environment = DiagnosticEnvironment(horizon=4)
    episode_ids, starts = environment.reset([prompt], [{"seed": 3, "split": "train"}])
    episode_id = episode_ids[0]
    assert len(starts[0].observation) == 2
    assert "_latent" not in json.dumps(starts[0].observation)
    assert "vcv_proxy" not in json.dumps(starts[0].observation)

    expected = candidate_proxy(world.case, world.prefix)
    choice = expected.ids[0]
    first = environment.step([episode_id], [choice])[0]
    assert first.trajectory.info["vcv_proxy"] == [
        {"assistant_turn": 1, "ids": list(expected.ids), "q": list(expected.q)}
    ]
    assert first.trajectory.info["diagnostic_history"] == [choice]
    assert "vcv_proxy" not in json.dumps(first.observation)

    while not first.done:
        available_commit = next(
            action.id
            for action in world.case.actions
            if action.kind == "commit"
        )
        first = environment.step([episode_id], [available_commit])[0]
    assert first.trajectory.total_reward in (0.0, 1.0)
    assert first.trajectory.total_reward == float(first.trajectory.info["diagnostic_success"])
    environment.cleanup([episode_id])


@pytest.mark.cpu
def test_diagnostic_rejects_case_context_mismatch():
    world = DiagnosticEnv(2, "holdout", horizon=4)
    prompt = json.dumps(world.observation(), sort_keys=True, separators=(",", ":"))
    environment = DiagnosticEnvironment(horizon=4)
    with pytest.raises(ValueError, match="prompt differs"):
        environment.reset([prompt], [{"seed": 3, "split": "holdout"}])


@pytest.mark.cpu
def test_one_token_length_cut_is_an_action():
    world = DiagnosticEnv(3, "train", horizon=4)
    prompt = json.dumps(world.observation(), sort_keys=True, separators=(",", ":"))
    environment = DiagnosticEnvironment(horizon=4)
    episode_id = environment.reset([prompt], [{"seed": 3, "split": "train"}])[0][0]
    choice = next(action.id for action in world.case.actions if action.kind == "commit")
    result = environment.step([episode_id], [choice], [{"finish_reason": "length"}])[0]
    assert result.done
    assert result.trajectory.info["diagnostic_history"] == [choice]
    assert len(result.trajectory.info["vcv_proxy"]) == 1
    assert not result.trajectory.messages[-1].untrainable
    environment.cleanup([episode_id])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
