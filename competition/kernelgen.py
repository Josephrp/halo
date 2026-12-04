"""Procedurally generate kernel-task cases in the reference-kernels task.yml schema.

Each case is a directory with ``task.yml`` (spec + tests/benchmarks grids),
``reference.py`` (``generate_input`` + ``ref_kernel`` + ``check_implementation``),
``task.py``, ``prompt.txt`` and a placeholder ``submission.py``. A manifest maps
disjoint ``train``/``holdout`` splits to case directories. Pure stdlib + PyYAML, so
it runs on a host without torch.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

REFERENCE_TEMPLATE = '''import torch
from task import input_t, output_t

TEST_DEVICE = "{device}"


def generate_input({args}, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
{gen_body}
    return {ret}


def ref_kernel(data):
{ref_body}


def check_implementation(custom_kernel, test):
    data = generate_input(**test)
    ref = ref_kernel(data)
    out = custom_kernel(data)
    if isinstance(ref, tuple):
        if not (isinstance(out, tuple) and len(out) == len(ref)):
            return False
        return all(
            o.shape == r.shape and torch.allclose(o, r, atol=1e-3, rtol=1e-3)
            for o, r in zip(out, ref)
        )
    if not hasattr(out, "shape") or out.shape != ref.shape:
        return False  # allclose broadcasts; a wrong-shaped output must not pass
    return torch.allclose(out, ref, atol=1e-3, rtol=1e-3)
'''

PROMPT_TEMPLATE = """Write an optimized PyTorch kernel for this workload.

Problem: {description}

The reference computes the output with ordinary PyTorch ops:

```python
{ref_source}
```

Reply with one Python file defining `custom_kernel(data)` that returns the correct
output, faster than the reference. No tests, no explanation, no markdown fences."""

PROBLEMS = {
    "vec_add": {
        "args": "size: int",
        "description": "elementwise sum of two vectors",
        "gen_body": "    a = torch.randn(size, device=TEST_DEVICE, generator=gen)\n    b = torch.randn(size, device=TEST_DEVICE, generator=gen)",
        "ret": "(a, b)",
        "ref_body": "    a, b = data\n    return a + b",
    },
    "vec_scale_relu": {
        "args": "size: int",
        "description": "scale a vector by a positive scalar then ReLU",
        "gen_body": "    a = torch.randn(size, device=TEST_DEVICE, generator=gen)\n    s = float(torch.rand(1, device=TEST_DEVICE, generator=gen)) * 4 + 0.5",
        "ret": "(a, s)",
        "ref_body": "    a, s = data\n    return torch.relu(a * s)",
    },
    "matmul_small": {
        "args": "m: int, n: int, k: int",
        "description": "matrix product of an m x k and a k x n matrix",
        "gen_body": "    a = torch.randn(m, k, device=TEST_DEVICE, generator=gen)\n    b = torch.randn(k, n, device=TEST_DEVICE, generator=gen)",
        "ret": "(a, b)",
        "ref_body": "    a, b = data\n    return a @ b",
    },
    "softmax_rows": {
        "args": "rows: int, cols: int",
        "description": "row-wise softmax of a matrix",
        "gen_body": "    x = torch.randn(rows, cols, device=TEST_DEVICE, generator=gen)",
        "ret": "x",
        "ref_body": "    x = data\n    return torch.softmax(x, dim=-1)",
    },
    "sum_reduce": {
        "args": "size: int",
        "description": "scalar sum of a vector",
        "gen_body": "    a = torch.randn(size, device=TEST_DEVICE, generator=gen)",
        "ret": "a",
        "ref_body": "    a = data\n    return a.sum()",
    },
}


def _arg_names(args: str) -> list[str]:
    return [part.split(":")[0].strip() for part in args.split(",")]


def _test_grid(spec: dict, sizes: list[int], seed_base: int) -> list[dict]:
    names = _arg_names(spec["args"])
    grid = []
    for i, size in enumerate(sizes):
        test = {names[0]: size}
        if len(names) > 1:
            test[names[1]] = max(8, size // 2)
        if len(names) > 2:
            test[names[2]] = max(8, size // 4)
        test["seed"] = seed_base + i
        grid.append(test)
    return grid


def generate_case(root: Path, problem: str, case_id: str, seed: int, device: str, sizes: list[int]) -> Path:
    """Write one case directory and return it."""
    spec = PROBLEMS[problem]
    case_dir = root / f"{problem}_{case_id}"
    case_dir.mkdir(parents=True, exist_ok=True)
    tests = _test_grid(spec, sizes, seed)
    benchmarks = [dict(t, seed=t["seed"] + 100_000) for t in tests]
    task_yml = {
        "files": [
            {"name": "submission.py", "source": "@SUBMISSION@"},
            {"name": "task.py", "source": "task.py"},
            {"name": "reference.py", "source": "reference.py"},
        ],
        "lang": "py",
        "description": spec["description"],
        "config": {"main": "eval.py"},
        "tests": tests,
        "benchmarks": benchmarks,
        "ranking_by": "geom",
        "device": device,
    }
    (case_dir / "task.yml").write_text(yaml.safe_dump(task_yml), encoding="utf-8")
    ref_source = REFERENCE_TEMPLATE.format(
        args=spec["args"], device=device, gen_body=spec["gen_body"], ret=spec["ret"], ref_body=spec["ref_body"]
    )
    (case_dir / "reference.py").write_text(ref_source, encoding="utf-8")
    (case_dir / "task.py").write_text("from typing import Any\ninput_t = Any\noutput_t = Any\n", encoding="utf-8")
    # Inline the reference into the placeholder submission: the verifier blocks
    # `import reference` from submissions, so a wrapper would fail its own case.
    (case_dir / "submission.py").write_text(
        ref_source + "\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n", encoding="utf-8"
    )
    ref_body = spec["ref_body"]
    prompt = PROMPT_TEMPLATE.format(
        description=spec["description"],
        ref_source="def ref_kernel(data):\n" + ref_body,
    )
    (case_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    return case_dir


def generate_dataset(
    output: Path,
    device: str,
    train: int,
    holdout: int,
    sizes: list[int],
    seed: int = 0,
    holdout_families: int = 2,
) -> dict:
    """Mint train/holdout cases; return the manifest.

    Whole workload families are disjoint across splits: holdout cases come only from
    ``holdout_families`` problem kinds that never appear in train, so a held-out score
    measures generalization to an unseen workload family, not recall of a seen one.
    """
    output.mkdir(parents=True, exist_ok=True)
    problems = list(PROBLEMS)
    random.Random(seed).shuffle(problems)
    if not 0 < holdout_families < len(problems):
        raise ValueError(f"holdout_families must be in 1..{len(problems) - 1}, got {holdout_families}")
    split_problems = {"train": problems[holdout_families:], "holdout": problems[:holdout_families]}
    manifest: dict = {"train": [], "holdout": [], "families": split_problems}
    for split, count, base in (("train", train, 100_000 + seed), ("holdout", holdout, 900_000 + seed)):
        probs = split_problems[split]
        for i in range(count):
            case_dir = generate_case(output, probs[i % len(probs)], f"{split}{i}", base + i, device, sizes)
            manifest[split].append(str(case_dir.relative_to(output)))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def write_jsonl(cases_root: Path, split: str, output: Path) -> int:
    """Write one dataset row per case: the case's prompt and its ``case`` context field."""
    manifest = json.loads((cases_root / "manifest.json").read_text(encoding="utf-8"))
    rows = 0
    with output.open("w", encoding="utf-8") as handle:
        for case in manifest[split]:
            prompt = (cases_root / case / "prompt.txt").read_text(encoding="utf-8")
            handle.write(json.dumps({"prompt": prompt, "case": case}) + "\n")
            rows += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--holdout", type=int, default=16)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 256, 1024, 4096])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--holdout-families",
        type=int,
        default=2,
        help="how many workload families are reserved exclusively for the holdout split",
    )
    parser.add_argument("--jsonl", action="store_true", help="only write <split>.jsonl rows from an existing manifest")
    args = parser.parse_args()
    if args.train < 1 or args.holdout < 1:
        parser.error("train and holdout counts must be positive")
    if args.jsonl:
        for split in ("train", "holdout"):
            rows = write_jsonl(args.output, split, args.output / f"{split}.jsonl")
            sys.stdout.write(f"wrote {rows} {split} rows to {args.output / (split + '.jsonl')}\n")
        return
    manifest = generate_dataset(
        args.output, args.device, args.train, args.holdout, args.sizes, args.seed, args.holdout_families
    )
    sys.stdout.write(
        f"generated {len(manifest['train'])} train + {len(manifest['holdout'])} holdout cases "
        f"(holdout families: {', '.join(manifest['families']['holdout'])}) in {args.output}\n"
    )


if __name__ == "__main__":
    main()
