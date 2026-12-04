"""Track 1 levers: dense kernel reward, kernelgen2 shape scaling, teacher verification filters."""

import random

from competition.kernelgen2 import SPECS, _sample_params, generate_dataset
from competition.teacher_gen import calibration_stats, verified_sft_rows
from halo.environments.tasks.coding.kernels import kernel_objective


def _verdict(all_pass, n_pass, n_tests, geom=1.0):
    return {"all_pass": all_pass, "n_pass": n_pass, "n_tests": n_tests, "geom_speedup": geom, "error": None}


def test_dense_reward_is_monotonic_in_tests_passed():
    cap = 4.0
    r_fail = kernel_objective(_verdict(False, 0, 4), True, cap, dense_reward=True)
    r_partial = kernel_objective(_verdict(False, 3, 4), True, cap, dense_reward=True)
    r_all = kernel_objective(_verdict(True, 4, 4, geom=2.0), True, cap, dense_reward=True)
    assert r_fail == 0.0 and r_fail < r_partial < r_all
    # no kernel extracted -> zero regardless
    assert kernel_objective(_verdict(True, 4, 4, geom=8.0), False, cap, dense_reward=True) == 0.0


def test_binary_reward_unchanged_when_dense_off():
    cap = 4.0
    assert kernel_objective(_verdict(False, 3, 4), True, cap, dense_reward=False) == 0.0
    assert kernel_objective(_verdict(True, 4, 4, geom=2.0), True, cap, dense_reward=False) == 0.5


def test_shape_scale_widens_log2_range():
    spec = SPECS["layernorm"]  # sizes (10, 24)
    small = [_sample_params(spec, random.Random(s), shape_scale=1)["size"] for s in range(50)]
    large = [_sample_params(spec, random.Random(s), shape_scale=2)["size"] for s in range(50)]
    assert max(small) <= 1 << 24
    # scale=2 doubles the span, so the max sampled size must not shrink
    assert max(large) >= max(small)


def test_generate_dataset_shape_scale_and_holdout(tmp_path):
    m1 = generate_dataset(tmp_path / "a", "cpu", train=4, holdout=2, seed=731, holdout_families=2, shape_scale=1)
    m2 = generate_dataset(tmp_path / "b", "cpu", train=4, holdout=2, seed=731, holdout_families=2, shape_scale=2)
    # same seed -> same family split; holdout families never appear in train
    assert m1["families"] == m2["families"]
    train_specs = {e["spec"] for e in m1["train"]}
    holdout_specs = set(m1["families"]["holdout"])
    assert not (train_specs & holdout_specs)


def test_verified_sft_rows_filters_unverified():
    rows = [
        {"prompt": "p1", "completion": "```python\ndef custom_kernel(data):\n    return data\n```",
         "full_verdict": {"all_pass": True}},
        {"prompt": "p2", "completion": "```python\ndef custom_kernel(data):\n    return 1\n```",
         "full_verdict": {"all_pass": False}},
        {"prompt": "p3", "completion": "no code here", "full_verdict": {"all_pass": True}},
    ]
    sft = verified_sft_rows(rows)
    assert len(sft) == 1 and sft[0]["prompt"] == "p1"


def test_calibration_stats_agreement():
    rows = [
        {"family": "gelu", "full_verdict": {"all_pass": True}, "proxy_verdict": {"all_pass": True},
         "full_seconds": 10.0, "proxy_seconds": 3.0},
        {"family": "gelu", "full_verdict": {"all_pass": False}, "proxy_verdict": {"all_pass": True},
         "full_seconds": 10.0, "proxy_seconds": 3.0},
    ]
    stats = calibration_stats(rows)
    fam = stats["families"]["gelu"]
    assert fam["n"] == 2 and fam["agreement"] == 0.5
    assert fam["proxy_pass_full_fail_frac"] == 0.5
    assert abs(fam["proxy_time_saving"] - 0.7) < 1e-9
