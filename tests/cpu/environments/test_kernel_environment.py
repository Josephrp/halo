"""The kernel environment grades a submitted kernel by hidden tests and speedup in a sandbox."""

import json

import pytest

from competition.kernelgen import generate_case
from halo.environments.registry import build_environment
from halo.environments.tasks.coding.kernels import extract_kernel_source, kernel_objective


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
    assert trajectory.info["kernel_full_seconds"] > 0.0
    assert trajectory.info["kernel_proxy_seconds"] > 0.0
    assert trajectory.info["kernel_proxy_pass_full_fail"] is False
    env.cleanup(episode_ids)


@pytest.mark.cpu
def test_episode_writes_a_rich_trace_line(tmp_path, monkeypatch):
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv("HALO_KERNEL_TRACE", str(trace))
    monkeypatch.setenv("HALO_KERNEL_SEED", "731")
    case_dir = generate_case(tmp_path, "vec_add", "holdout0", seed=9, device="cpu", sizes=[64])
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    env = build_environment(
        "kernel",
        {"cases_root": str(tmp_path), "sandbox_backend": "local", "grade_timeout": 60.0},
    )
    episode_ids, _ = env.reset([prompt], [{"case": case_dir.name}])
    code = (case_dir / "submission.py").read_text(encoding="utf-8")
    env.step(episode_ids, [code])
    env.cleanup(episode_ids)
    (record,) = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert record["seed"] == "731"
    assert record["case"] == case_dir.name
    assert record["family"] == "vec_add"
    assert record["prompt"] == prompt
    assert record["completion"] == code
    assert "def custom_kernel" in record["source"]
    assert record["verdict"]["all_pass"] is True
    assert record["proxy_verdict"]["all_pass"] is True
    assert record["full_seconds"] > 0.0 and record["proxy_seconds"] > 0.0
    assert record["proxy_pass_full_fail"] is False
    assert "commit" in record and "job_id" in record and "ts" in record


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


@pytest.mark.cpu
def test_fast_p_metrics_emitted(tmp_path):
    case_dir = generate_case(tmp_path, "vec_add", "train9", seed=11, device="cpu", sizes=[64])
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    env = build_environment(
        "kernel",
        {"cases_root": str(tmp_path), "sandbox_backend": "local", "grade_timeout": 60.0},
    )
    episode_ids, _ = env.reset([prompt], [{"case": case_dir.name}])
    code = (case_dir / "submission.py").read_text(encoding="utf-8")
    step = env.step(episode_ids, [code])[0]
    metrics = env.rollout_metrics(step.trajectory)
    for p in (1.0, 1.5, 2.0):
        assert f"outcome/kernel_fast_p@{p}" in metrics
    # reference passes all tests; fast_p@1.0 depends on timing noise around 1.0x
    assert metrics["outcome/kernel_fast_p@1.0"] in (0.0, 1.0)
    # speedup is timing-dependent (a fast host can exceed any fixed threshold), so only check the value is binary
    assert metrics["outcome/kernel_fast_p@2.0"] in (0.0, 1.0)
    env.cleanup(episode_ids)


@pytest.mark.cpu
def test_run_fix_two_turn_episode(tmp_path):
    case_dir = generate_case(tmp_path, "vec_add", "train10", seed=12, device="cpu", sizes=[64])
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    env = build_environment(
        "kernel",
        {"cases_root": str(tmp_path), "sandbox_backend": "local", "grade_timeout": 60.0,
         "run_fix": True, "max_turns": 2},
    )
    episode_ids, _ = env.reset([prompt], [{"case": case_dir.name}])
    broken = "import torch\n\ndef custom_kernel(data):\n    return torch.zeros(())\n"
    step1 = env.step(episode_ids, [broken])[0]
    assert not step1.done  # run-and-fix: verifier feedback returned, episode continues
    last_user = [m for m in step1.trajectory.messages if m.role == "user"][-1]
    assert "[verifier]" in last_user.content and "FAIL" in last_user.content
    assert step1.trajectory.info.get("kernel_fix_proxy_verdict", {}).get("all_pass") is False
    good = (case_dir / "submission.py").read_text(encoding="utf-8")
    step2 = env.step(episode_ids, [good])[0]
    assert step2.done
    assert step2.trajectory.info["kernel_all_pass"] is True
    env.cleanup(episode_ids)


@pytest.mark.cpu
def test_submission_cannot_import_reference(tmp_path):
    """Soundness: a submission wrapping `import reference` must fail, not pass at ~1x."""
    case_dir = generate_case(tmp_path, "vec_add", "train0", seed=5, device="cpu", sizes=[64, 256])
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    env = build_environment(
        "kernel",
        {"cases_root": str(tmp_path), "sandbox_backend": "local", "grade_timeout": 60.0},
    )
    episode_ids, _ = env.reset([prompt], [{"case": case_dir.name}])
    cheat = "from reference import ref_kernel\n\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n"
    step = env.step(episode_ids, [cheat])[0]
    assert step.trajectory.info["kernel_all_pass"] is False
    assert step.trajectory.total_reward == 0.0
    assert "reference" in (step.trajectory.info.get("kernel_error") or "")
    env.cleanup(episode_ids)


@pytest.mark.cpu
def test_kernel_objective_monotonic_and_modes():
    def v(all_pass, n_pass, n_tests, geom):
        return {"all_pass": all_pass, "n_pass": n_pass, "n_tests": n_tests, "geom_speedup": geom}

    # binary: only all-pass earns (capped) speedup
    assert kernel_objective(v(False, 3, 4, 4.0), True, 4.0, False) == 0.0
    assert kernel_objective(v(True, 4, 4, 4.0), True, 4.0, False) == 1.0
    assert kernel_objective(v(True, 4, 4, 8.0), True, 4.0, False) == 1.0  # capped
    assert kernel_objective(v(True, 4, 4, 2.0), True, 4.0, False) == 0.5
    assert kernel_objective(v(True, 4, 4, 4.0), False, 4.0, False) == 0.0  # no kernel
    # dense: partial credit is monotone in n_pass and adds speedup on all-pass
    assert kernel_objective(v(False, 1, 4, 4.0), True, 4.0, True) == 0.25
    assert kernel_objective(v(False, 3, 4, 4.0), True, 4.0, True) == 0.75
    assert kernel_objective(v(True, 4, 4, 2.0), True, 4.0, True) == 1.5
    # proxy q uses the SAME objective on the proxy grid -> same scale as r
    proxy = v(True, 1, 1, 2.0)
    full = v(True, 4, 4, 2.0)
    assert kernel_objective(proxy, True, 4.0, True) == 1.5
    assert kernel_objective(full, True, 4.0, True) == 1.5
