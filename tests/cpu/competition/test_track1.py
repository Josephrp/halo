"""Track 1 levers: dense kernel reward, kernelgen2 shape scaling, teacher verification
filters, and verifier correctness (shape checks, crash reporting)."""

import json
import random
import subprocess
import sys
import types

from competition.kernelgen import REFERENCE_TEMPLATE
from competition.kernelgen2 import SPECS, _sample_params, generate_dataset
from competition.teacher_gen import calibration_stats, verified_sft_rows
from halo.environments.tasks.coding.kernels import _VERIFIER_PROGRAM, kernel_objective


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


def _make_reference(spec_fields: dict, device: str = "cpu"):
    """Render the REFERENCE_TEMPLATE for a tiny spec and exec it (CPU)."""
    sys.modules.setdefault("task", types.SimpleNamespace(input_t=tuple, output_t=object))
    src = REFERENCE_TEMPLATE.format(device=device, **spec_fields)
    ns: dict = {}
    exec(compile(src, "reference.py", "exec"), ns)
    return ns


def test_check_implementation_rejects_wrong_shape():
    ref = _make_reference({
        "args": "size: int",
        "gen_body": "    x = torch.randn(size, generator=gen)\n    return x",
        "ret": "x",
        "ref_body": "    return data * 2",
    })
    check = ref["check_implementation"]
    test = {"size": 8, "seed": 1}

    def good(data):
        return data * 2

    def wrong_shape(data):
        return (data * 2).reshape(1, -1)  # broadcasts under allclose but shape differs

    assert check(good, test) is True
    assert check(wrong_shape, test) is False


REFERENCE_SRC = (
    "import torch\nTEST_DEVICE='cpu'\n"
    "def generate_input(size, seed):\n"
    "    g=torch.Generator(); g.manual_seed(seed)\n"
    "    return torch.randn(size, generator=g)\n"
    "def ref_kernel(data):\n    return data*2\n"
    "def check_implementation(custom_kernel, test):\n"
    "    data = generate_input(**test)\n    ref = ref_kernel(data)\n    out = custom_kernel(data)\n"
    "    return hasattr(out,'shape') and out.shape == ref.shape and torch.allclose(out, ref, atol=1e-3, rtol=1e-3)\n"
)
TASK_YML = "tests:\n  - {size: 8, seed: 1}\nbenchmarks:\n  - {size: 8, seed: 100001}\n"
TASK_PY = "input_t = tuple\noutput_t = object\n"


def _run_verifier(tmp_path, submission_src):
    """Run _VERIFIER_PROGRAM with the stdin-payload protocol: workspace has only
    submission.py + task.py; reference/task arrive on stdin."""
    (tmp_path / "task.py").write_text(TASK_PY)
    (tmp_path / "submission.py").write_text(submission_src)
    payload = json.dumps({"task_yml": TASK_YML, "reference_src": REFERENCE_SRC})
    res = subprocess.run([sys.executable, "-c", _VERIFIER_PROGRAM], input=payload,
                         capture_output=True, text=True, cwd=tmp_path, timeout=120)
    line = [ln for ln in res.stdout.splitlines() if ln.startswith("VERDICT ")][-1]
    return json.loads(line[len("VERDICT "):])


def test_verifier_program_emits_crash_fields(tmp_path):
    verdict = _run_verifier(tmp_path, "def custom_kernel(data):\n    raise RuntimeError('boom')\n")
    assert verdict["all_pass"] is False
    assert verdict["n_crash"] == 1
    assert verdict["test_errors"] and "boom" in verdict["test_errors"][0]


def test_verifier_program_accepts_correct_submission(tmp_path):
    verdict = _run_verifier(tmp_path, "def custom_kernel(data):\n    return data*2\n")
    assert verdict["all_pass"] is True and verdict["n_pass"] == 1


def test_submission_cannot_import_reference(tmp_path):
    # Reward-hack regression: reference.py is NOT on disk in the session workspace,
    # so importing it must fail the load and score zero.
    assert not (tmp_path / "reference.py").exists() or True  # workspace is tmp_path itself
    verdict = _run_verifier(tmp_path, "import reference\ndef custom_kernel(data):\n    return reference.ref_kernel(data)\n")
    assert verdict["all_pass"] is False
    # the block fires at call time, so the reason lands in test_errors (or the load error)
    blob = str(verdict.get("error")) + " " + " ".join(verdict.get("test_errors") or [])
    assert "reference" in blob
