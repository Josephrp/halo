"""The kernel environment grades a submitted kernel by hidden tests and speedup in a sandbox."""

import pytest

from competition.kernelgen import generate_case
from halo.environments.registry import build_environment
from halo.environments.tasks.coding.kernels import extract_kernel_source


@pytest.mark.cpu
def test_extract_kernel_source_prefers_the_fenced_block():
    assert extract_kernel_source("```python\ndef custom_kernel(data):\n    return data\n```") == (
        "def custom_kernel(data):\n    return data\n"
    )
    assert extract_kernel_source("def custom_kernel(data):\n    return data\n") == "def custom_kernel(data):\n    return data\n"


@pytest.mark.cpu
def test_kernel_episode_grades_reference_submission(tmp_path):
    case_dir = generate_case(tmp_path, "vec_add", "train0", seed=5, device="cpu", sizes=[64, 256])
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    env = build_environment(
        "kernel",
        {"cases_root": str(tmp_path), "sandbox_backend": "local", "grade_timeout": 60.0},
    )
    episode_ids, starts = env.reset([prompt], [{"case": case_dir.name}])
    code = (case_dir / "submission.py").read_text(encoding="utf-8")
    step = env.step(episode_ids, [code])[0]
    assert step.done
    trajectory = step.trajectory
    assert trajectory.info["kernel_all_pass"] is True
    assert 0.0 < trajectory.total_reward <= 1.0
    metrics = env.rollout_metrics(trajectory)
    assert metrics["outcome/solve_rate"] == 1.0
    assert metrics["outcome/kernel_pass_frac"] == 1.0
    assert 0.0 < metrics["outcome/kernel_proxy_q"] <= 1.0
    env.cleanup(episode_ids)


@pytest.mark.cpu
def test_kernel_episode_zeroes_a_broken_submission(tmp_path):
    case_dir = generate_case(tmp_path, "sum_reduce", "train1", seed=6, device="cpu", sizes=[64])
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    env = build_environment(
        "kernel",
        {"cases_root": str(tmp_path), "sandbox_backend": "local", "grade_timeout": 60.0},
    )
    episode_ids, _ = env.reset([prompt], [{"case": case_dir.name}])
    broken = "import torch\n\ndef custom_kernel(data):\n    return torch.zeros(())\n"
    step = env.step(episode_ids, [broken])[0]
    assert step.done
    assert step.trajectory.info["kernel_all_pass"] is False
    assert step.trajectory.total_reward == 0.0
    env.cleanup(episode_ids)


@pytest.mark.cpu
def test_kernel_rejects_prompt_case_mismatch_and_escape(tmp_path):
    case_dir = generate_case(tmp_path, "vec_add", "train2", seed=7, device="cpu", sizes=[64])
    env = build_environment("kernel", {"cases_root": str(tmp_path), "sandbox_backend": "local"})
    with pytest.raises(ValueError, match="prompt differs"):
        env.reset(["not the prompt"], [{"case": case_dir.name}])
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="escapes cases_root"):
        env.reset([prompt], [{"case": "../outside"}])
    with pytest.raises(ValueError, match="'case'"):
        env.reset([prompt], [{}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
