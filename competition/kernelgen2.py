"""Fresh-instance kernel problem generator: real workload *specs*, randomized instances.

Anti-memorization design: the workload families below are modeled on real GPU-Mode /
Popcorn kernels (softmax, layernorm, gelu, attention head, matmul, reductions), but every
instance randomizes shapes (log-uniform up to 2^24), dtypes, and operator parameters from a
per-case seed, so no two instances — and no train/eval item — are duplicates of any public
problem. Train and holdout reserve whole spec families (``--holdout-families``).

Output format is identical to ``kernelgen`` (task.yml + reference.py + task.py +
prompt.txt + submission.py + manifest.json + <split>.jsonl), so ``KernelEnvironment``
grades it unmodified. Pure stdlib + PyYAML, so it runs on a host without torch.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

from competition.kernelgen import PROMPT_TEMPLATE, REFERENCE_TEMPLATE

# Each spec: gen_body/ret/ref_body are format templates over the sampled params.
# sizes: (log2_min, log2_max) — real kernel grids go up to 2^24.
SPECS: dict[str, dict] = {
    "softmax_rows": {
        "args": "size: int, dim: int, seed: int",
        "sizes": (10, 12),  # square matrix: 2^24 x 2^24 would not fit; cap at 4096^2
        "dtypes": ["float32", "float64"],
        "dims": [0, 1],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((size, size), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, dim",
        "ret": "(x, dim)",
        "ref_body": "    x, dim = data\n    return torch.softmax(x, dim=dim)",
        "description": "Row/column softmax of a square matrix.",
    },
    "layernorm": {
        "args": "size: int, eps: float, seed: int",
        "sizes": (10, 24),
        "dtypes": ["float32", "float64"],
        "eps_choices": [1e-5, 1e-6, 1e-3],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.rand(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) + 0.5\n    b = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, w, b, eps",
        "ret": "(x, w, b, eps)",
        "ref_body": "    x, w, b, eps = data\n    mu = x.mean()\n    var = x.var(unbiased=False)\n    return (x - mu) / torch.sqrt(var + eps) * w + b",
        "description": "Layer normalization over a vector with learned weight and bias.",
    },
    "gelu_activation": {
        "args": "size: int, approximate: str, seed: int",
        "sizes": (10, 24),
        "dtypes": ["float32", "float64"],
        "approximate_choices": ["none", "tanh"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 3\n    return x, approximate",
        "ret": "(x, approximate)",
        "ref_body": "    x, approximate = data\n    return torch.nn.functional.gelu(x, approximate=approximate)",
        "description": "GELU activation (exact or tanh approximation) on a vector.",
    },
    "matmul_tiled": {
        "args": "m: int, n: int, k: int, seed: int",
        "sizes": (5, 11),
        "dtypes": ["float32", "float64"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    a = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    b = torch.randn((k, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return a, b",
        "ret": "(a, b)",
        "ref_body": "    a, b = data\n    return a @ b",
        "description": "Matrix multiply of two random matrices.",
    },
    "attention_head": {
        "args": "seq: int, head_dim: int, seed: int",
        "sizes": (6, 12),
        "dims": (16, 32, 64, 128),
        "dtypes": ["float32"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    k = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    v = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return q, k, v",
        "ret": "(q, k, v)",
        "ref_body": "    q, k, v = data\n    seq, head_dim = q.shape\n    scores = (q @ k.T) / (head_dim ** 0.5)\n    return torch.softmax(scores, dim=-1) @ v",
        "description": "Single-head scaled dot-product attention.",
    },
    "sum_reduce_2d": {
        "args": "rows: int, cols: int, dim: int, seed: int",
        "sizes": (8, 12),  # rows*cols stays <= 2^24
        "dtypes": ["float32", "float64"],
        "dims": [0, 1],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((rows, cols), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, dim",
        "ret": "(x, dim)",
        "ref_body": "    x, dim = data\n    return x.sum(dim=dim)",
        "description": "Sum reduction of a matrix along one dimension.",
    },
    "relu": {
        "args": "size: int, seed: int",
        "sizes": (10, 24),
        "dtypes": ["float32", "float64"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 2\n    return x",
        "ret": "x",
        "ref_body": "    x = data\n    return torch.relu(x)",
        "description": "ReLU activation on a vector.",
    },
    "cumsum_1d": {
        "args": "size: int, seed: int",
        "sizes": (10, 22),
        "dtypes": ["float32", "float64"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x",
        "ret": "x",
        "ref_body": "    x = data\n    return torch.cumsum(x, dim=0)",
        "description": "Cumulative sum of a vector.",
    },
    "transpose_2d": {
        "args": "rows: int, cols: int, seed: int",
        "sizes": (8, 12),
        "dtypes": ["float32", "float64"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((rows, cols), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x",
        "ret": "x",
        "ref_body": "    x = data\n    return x.t()",
        "description": "Transpose of a 2-D matrix.",
    },
    "maxpool_rows": {
        "args": "rows: int, cols: int, k: int, seed: int",
        "sizes": (8, 11),
        "dtypes": ["float32"],
        "k_choices": [2, 3, 4, 5],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((rows, cols), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, k",
        "ret": "(x, k)",
        "ref_body": "    x, k = data\n    return torch.nn.functional.max_pool1d(x.unsqueeze(0), kernel_size=k).squeeze(0)",
        "description": "1-D max pooling over the columns of each row.",
    },
    "rmsnorm": {
        "args": "size: int, eps: float, seed: int",
        "sizes": (10, 24),
        "dtypes": ["float32", "float64"],
        "eps_choices": [1e-5, 1e-6, 1e-3],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.rand(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) + 0.5\n    return x, w, eps",
        "ret": "(x, w, eps)",
        "ref_body": "    x, w, eps = data\n    ms = (x * x).mean()\n    return x / torch.sqrt(ms + eps) * w",
        "description": "RMS normalization (Mistral-style: no mean subtraction, no bias) with learned weight.",
    },
    "swiglu": {
        "args": "size: int, seed: int",
        "sizes": (10, 24),
        "dtypes": ["float32", "float64"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x1 = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    x2 = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x1, x2",
        "ret": "(x1, x2)",
        "ref_body": "    x1, x2 = data\n    return torch.nn.functional.silu(x1) * x2",
        "description": "SwiGLU gating (Mistral-style): silu(x1) * x2.",
    },
    "ternary_matmul": {
        "args": "m: int, n: int, k: int, seed: int",
        "sizes": (5, 11),
        "dtypes": ["float32"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.randint(-1, 2, (n, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, w",
        "ret": "(x, w)",
        "ref_body": "    x, w = data\n    return x @ w.T",
        "description": "Matmul with ternary weights {-1,0,+1} (LittleBit 1.5-bit style).",
    },
    "int4_dequant_matmul": {
        "args": "m: int, n: int, k: int, seed: int",
        "sizes": (5, 11),
        "dtypes": ["float32"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    q = torch.randint(0, 16, (n, k), device=TEST_DEVICE, dtype=torch.int8, generator=gen)\n    g = 64\n    scales = torch.rand((n, k // g), device=TEST_DEVICE, dtype=DTYPE, generator=gen) + 0.01\n    return x, q, scales",
        "ret": "(x, q, scales)",
        "ref_body": "    x, q, scales = data\n    g = scales.shape[1]\n    w = (q.float() - 7.5).repeat_interleave(g, dim=1)[:, :q.shape[1]] * scales.repeat_interleave(g, dim=1)[:, :q.shape[1]]\n    return x @ w.T",
        "description": "Dequantize int4 codes with per-group scales and matmul (quantized-linear layer).",
    },
    "pack_nibbles": {
        "args": "size: int, seed: int",
        "sizes": (10, 20),
        "dtypes": ["int8"],
        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randint(0, 16, (size + size % 2,), device=TEST_DEVICE, dtype=torch.int8, generator=gen)\n    return x",
        "ret": "x",
        "ref_body": "    x = data\n    if x.shape[0] % 2:\n        x = torch.cat([x, torch.zeros(1, dtype=x.dtype, device=x.device)])\n    return (x[0::2].to(torch.uint8) << 4) | x[1::2].to(torch.uint8)",
        "description": "Pack int4 codes two-per-byte into uint8 (payload packing).",
    },
}


def _sample_params(spec: dict, rng: random.Random, shape_scale: int = 1) -> dict:
    lo, hi = spec["sizes"]
    hi_eff = min(24, lo + max(1, shape_scale) * (hi - lo))  # shape_scale widens the log2 range
    size = 1 << rng.randint(lo, hi_eff)
    params = {"DTYPE": "torch." + rng.choice(spec["dtypes"])}
    if "dims" in spec:
        params["dim"] = rng.choice(spec["dims"])
    if "eps_choices" in spec:
        params["eps"] = rng.choice(spec["eps_choices"])
    if "approximate_choices" in spec:
        params["approximate"] = rng.choice(spec["approximate_choices"])
    if "k_choices" in spec:
        params["k"] = rng.choice(spec["k_choices"])
    if "dims" in spec and spec.get("args", "").startswith("seq"):
        params["seq"] = 1 << rng.randint(lo, hi_eff)
        params["head_dim"] = rng.choice(spec["dims"])
    elif "rows" in spec["args"]:
        params["rows"] = 1 << rng.randint(lo, hi_eff)
        params["cols"] = min(1 << rng.randint(lo, hi_eff), (1 << 24) // params["rows"])
        if "dims" in spec:
            params["dim"] = rng.choice(spec["dims"])
    elif "m:" in spec["args"]:
        params["m"] = 1 << rng.randint(lo, hi_eff)
        params["n"] = 1 << rng.randint(lo, hi_eff)
        params["k"] = 1 << rng.randint(*spec["sizes"])
    else:
        params["size"] = size
        if "dim" in spec["args"]:
            params["dim"] = rng.choice(spec["dims"])
    return params


def _test_grid(spec: dict, params: dict, rng: random.Random, n_tests: int = 4) -> list[dict]:
    arg_names = [p.split(":")[0].strip() for p in spec["args"].split(",")]
    grid = []
    for i in range(n_tests):
        test = {}
        for name in arg_names:
            if name == "seed":
                test[name] = 1000 * (i + 1) + rng.randint(0, 999)
            elif name in ("size", "rows", "cols", "m", "n", "k", "seq", "head_dim"):
                base = params.get(name, 1024)
                test[name] = max(8, base // (2 ** i) if i else base)
            else:
                test[name] = params[name]
        grid.append(test)
    return grid


def generate_instance(root: Path, spec_name: str, case_id: str, seed: int, device: str, shape_scale: int = 1) -> tuple[Path, dict]:
    """Write one randomized case directory; return (case_dir, sampled_params)."""
    spec = SPECS[spec_name]
    rng = random.Random(seed)
    params = _sample_params(spec, rng, shape_scale)
    case_dir = root / f"{spec_name}_{case_id}"
    case_dir.mkdir(parents=True, exist_ok=True)
    tests = _test_grid(spec, params, rng)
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
    # REFERENCE_TEMPLATE appends its own `seed: int` parameter; drop it from the spec args.
    args = ", ".join(p for p in spec["args"].split(",") if p.split(":")[0].strip() != "seed")
    ref_source = REFERENCE_TEMPLATE.format(
        args=args, device=device, gen_body=spec["gen_body"].format(**params), ret=spec["ret"], ref_body=spec["ref_body"]
    ).replace("DTYPE", params["DTYPE"])
    (case_dir / "reference.py").write_text(ref_source, encoding="utf-8")
    (case_dir / "task.py").write_text("from typing import Any\ninput_t = Any\noutput_t = Any\n", encoding="utf-8")
    # Inline the reference into the known-good submission: the verifier blocks
    # `import reference` from submissions, so a wrapper would fail its own case.
    (case_dir / "submission.py").write_text(
        ref_source + "\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n", encoding="utf-8"
    )
    prompt = PROMPT_TEMPLATE.format(
        description=spec["description"], ref_source="def ref_kernel(data):\n" + spec["ref_body"]
    )
    (case_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    return case_dir, params


def generate_dataset(
    output: Path, device: str, train: int, holdout: int, seed: int = 0, holdout_families: int = 2,
    shape_scale: int = 1, n_families: int = 0,
) -> dict:
    """Mint train/holdout instances with whole spec families reserved for holdout."""
    output.mkdir(parents=True, exist_ok=True)
    specs = list(SPECS)
    if n_families:
        specs = specs[:n_families]
    random.Random(seed).shuffle(specs)
    if not 0 < holdout_families < len(specs):
        raise ValueError(f"holdout_families must be in 1..{len(specs) - 1}, got {holdout_families}")
    split_specs = {"train": specs[holdout_families:], "holdout": specs[:holdout_families]}
    manifest: dict = {"train": [], "holdout": [], "families": split_specs, "generator": "kernelgen2"}
    for split, count, base in (("train", train, 100_000 + seed), ("holdout", holdout, 900_000 + seed)):
        for i in range(count):
            spec_name = split_specs[split][i % len(split_specs[split])]
            case_dir, params = generate_instance(output, spec_name, f"{split}{i}", base + i, device, shape_scale)
            manifest[split].append({"case": str(case_dir.relative_to(output)), "spec": spec_name, "params": params})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for split in ("train", "holdout"):
        rows = 0
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for entry in manifest[split]:
                prompt = (output / entry["case"] / "prompt.txt").read_text(encoding="utf-8")
                handle.write(json.dumps({"prompt": prompt, "case": entry["case"]}) + "\n")
                rows += 1
        out_name = output / (split + ".jsonl")
        sys.stdout.write(f"wrote {rows} {split} rows to {out_name}" + chr(10))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--train", type=int, default=24)
    parser.add_argument("--holdout", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--holdout-families", type=int, default=2)
    parser.add_argument("--n-families", type=int, default=0, help="truncate SPECS to the first N families (reproduce older case sets)")
    parser.add_argument("--shape-scale", type=int, default=1, help="widen the log2 size range (1 = current sizes; larger = bigger kernels, slower verifier, more proxy/full divergence)")
    args = parser.parse_args()
    if args.train < 1 or args.holdout < 1:
        parser.error("train and holdout counts must be positive")
    if args.shape_scale < 1:
        parser.error("--shape-scale must be >= 1")
    manifest = generate_dataset(args.output, args.device, args.train, args.holdout, args.seed, args.holdout_families, args.shape_scale, args.n_families)
    sys.stdout.write(
        f"generated {len(manifest['train'])} train + {len(manifest['holdout'])} holdout instances "
        f"(holdout families: {', '.join(manifest['families']['holdout'])}) in {args.output}" + chr(10)
    )


if __name__ == "__main__":
    main()
