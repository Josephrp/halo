"""The procedural kernel generator is deterministic and keeps train/holdout disjoint."""

import json

import pytest
import yaml

from competition.kernelgen import PROBLEMS, PROMPT_TEMPLATE, generate_case, generate_dataset, write_jsonl
from competition.kernelgen2 import generate_dataset as generate_dataset2


@pytest.mark.cpu
def test_generator_is_deterministic(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    m1 = generate_dataset(first, "cpu", train=4, holdout=2, sizes=[64, 256], seed=7)
    m2 = generate_dataset(second, "cpu", train=4, holdout=2, sizes=[64, 256], seed=7)
    assert m1 == m2
    for case in m1["train"] + m1["holdout"]:
        assert (first / case / "reference.py").read_bytes() == (second / case / "reference.py").read_bytes()


@pytest.mark.cpu
def test_splits_are_disjoint_and_holdout_families_are_exclusive(tmp_path):
    manifest = generate_dataset(tmp_path, "cpu", train=10, holdout=5, sizes=[64], seed=1, holdout_families=2)
    assert not set(manifest["train"]) & set(manifest["holdout"])
    train_families = {case.rsplit("_", 1)[0] for case in manifest["train"]}
    holdout_families = {case.rsplit("_", 1)[0] for case in manifest["holdout"]}
    # Whole workload families stay out of the calibration (train) set.
    assert not train_families & holdout_families
    assert holdout_families == set(manifest["families"]["holdout"])
    assert train_families == set(manifest["families"]["train"])
    assert train_families | holdout_families == set(PROBLEMS)


@pytest.mark.cpu
def test_case_files_match_the_task_yml_schema(tmp_path):
    case_dir = generate_case(tmp_path, "matmul_small", "t0", seed=42, device="cpu", sizes=[64, 128, 256])
    task = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
    assert task["lang"] == "py"
    assert task["ranking_by"] == "geom"
    assert len(task["tests"]) == 3
    assert all({"m", "n", "k", "seed"} <= set(t) for t in task["tests"])
    assert len(task["benchmarks"]) == 3
    ref = (case_dir / "reference.py").read_text(encoding="utf-8")
    assert "def generate_input(m: int, n: int, k: int, seed: int)" in ref
    assert "def ref_kernel(data)" in ref
    assert "def check_implementation" in ref
    prompt = (case_dir / "prompt.txt").read_text(encoding="utf-8")
    assert prompt == PROMPT_TEMPLATE.format(description=PROBLEMS["matmul_small"]["description"],
                                             ref_source="def ref_kernel(data):\n    a, b = data\n    return a @ b")


@pytest.mark.cpu
def test_jsonl_rows_carry_prompt_and_case(tmp_path):
    generate_dataset(tmp_path, "cpu", train=3, holdout=1, sizes=[64], seed=0)
    rows = write_jsonl(tmp_path, "train", tmp_path / "train.jsonl")
    assert rows == 3
    first = json.loads((tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(first) == {"prompt", "case"}
    assert first["prompt"] == (tmp_path / first["case"] / "prompt.txt").read_text(encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.cpu
def test_kernelgen2_instances_are_fresh_and_family_disjoint(tmp_path):
    m1 = generate_dataset2(tmp_path / "a", "cpu", train=8, holdout=4, seed=731, holdout_families=2)
    m2 = generate_dataset2(tmp_path / "b", "cpu", train=8, holdout=4, seed=731, holdout_families=2)
    # deterministic per seed
    assert [e["case"] for e in m1["train"]] == [e["case"] for e in m2["train"]]
    train_f = {e["spec"] for e in m1["train"]}
    hold_f = {e["spec"] for e in m1["holdout"]}
    assert not train_f & hold_f
    # instances within a family differ (anti-memorization): distinct params or tests
    params = [json.dumps(e["params"], sort_keys=True) for e in m1["train"]]
    assert len(set(params)) > 1
