"""Procedural reference-mutation data generation for the kernel track.

Instead of (or alongside) API teachers, generate candidate kernels by applying a
library of semantics-preserving strategy variants to each case's reference kernel,
verify every candidate with the procedural ``kernel_compile_run`` verifier, and keep
the attempts as multi-turn trajectories (draft -> verifier feedback -> next draft).
No LLM is involved anywhere: candidates are code, verdicts are compile+run results.

Usage (on a GPU box / Modal L4):
    python -m competition.kernel_mutate --data competition/data/kernels-mt-64122 \
        --limit 400 --seed 20481 --out /tmp/proc --flush-every 25 \
        --flush-repo Tonic/halo-kernel-mt-pending --out-name pending-proc-20481.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.kernels import run_kernel_verifier

from competition.verifiers import get_verifier

# One entry per family: a list of (label, body) candidate implementations of
# custom_kernel(data). Bodies must unpack `data` exactly like the family reference.
# A few "buggy" variants are included on purpose: they create realistic failing
# turns (the verifier rejects them), which become the "rejected" side of DPO data.
VARIANTS: dict[str, list[tuple[str, str]]] = {
    "softmax_rows": [
        ("torch_softmax", "    x, dim = data\n    return torch.softmax(x, dim=dim)"),
        ("manual_stable", "    x, dim = data\n    z = x - x.max(dim=dim, keepdim=True).values\n    e = torch.exp(z)\n    return e / e.sum(dim=dim, keepdim=True)"),
        ("chunked_rows", "    x, dim = data\n    out = torch.empty_like(x)\n    for i in range(x.shape[0]):\n        row = x[i]\n        z = row - row.max()\n        e = torch.exp(z)\n        out[i] = e / e.sum()\n    return out"),
        ("buggy_no_max_subtract", "    x, dim = data\n    e = torch.exp(x)\n    return e / e.sum(dim=dim, keepdim=True)"),
        ("double_softmax", "    x, dim = data\n    return torch.softmax(x.double(), dim=dim).to(x.dtype)"),
        ("logsumexp_style", "    x, dim = data\n    m = x.max(dim=dim, keepdim=True).values\n    lse = m + torch.log(torch.exp(x - m).sum(dim=dim, keepdim=True))\n    return torch.exp(x - lse)"),
    ],
    "layernorm": [
        ("manual", "    x, w, b, eps = data\n    mu = x.mean()\n    var = x.var(unbiased=False)\n    return (x - mu) / torch.sqrt(var + eps) * w + b"),
        ("functional", "    x, w, b, eps = data\n    return torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b, eps)"),
        ("buggy_unbiased_var", "    x, w, b, eps = data\n    mu = x.mean()\n    var = x.var(unbiased=True)\n    return (x - mu) / torch.sqrt(var + eps) * w + b"),
        ("rms_style", "    x, w, b, eps = data\n    ms = (x * x).mean()\n    return (x / torch.sqrt(ms + eps)) * w + b"),
    ],
    "gelu_activation": [
        ("functional", "    x, approximate = data\n    return torch.nn.functional.gelu(x, approximate=approximate)"),
        ("erf_exact", "    x, approximate = data\n    from torch import erf, sqrt\n    return 0.5 * x * (1 + erf(x / sqrt(2))) if approximate == 'none' else torch.nn.functional.gelu(x, approximate=approximate)"),
        ("tanh_approx_always", "    x, approximate = data\n    return 0.5 * x * (1 + torch.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))"),
        ("sigmoid_approx", "    x, approximate = data\n    return x * torch.sigmoid(1.702 * x)"),
    ],
    "matmul_tiled": [
        ("matmul", "    a, b = data\n    return a @ b"),
        ("einsum", "    a, b = data\n    return torch.einsum('mk,kn->mn', a, b)"),
        ("tiled_loop", "    a, b = data\n    m, k = a.shape\n    k2, n = b.shape\n    out = torch.zeros((m, n), device=a.device, dtype=a.dtype)\n    T = 64\n    for i in range(0, m, T):\n        for j in range(0, n, T):\n            for p in range(0, k, T):\n                out[i:i+T, j:j+T] += a[i:i+T, p:p+T] @ b[p:p+T, j:j+T]\n    return out"),
        ("buggy_transpose", "    a, b = data\n    return a @ b.T"),
        ("bmm_batched", "    a, b = data\n    return torch.bmm(a.unsqueeze(0), b.unsqueeze(0)).squeeze(0)"),
        ("chunked_cols", "    a, b = data\n    outs = []\n    for j in range(0, b.shape[1], 128):\n        outs.append(a @ b[:, j:j+128])\n    return torch.cat(outs, dim=1)"),
    ],
    "attention_head": [
        ("manual", "    q, k, v = data\n    seq, head_dim = q.shape\n    scores = (q @ k.T) / (head_dim ** 0.5)\n    return torch.softmax(scores, dim=-1) @ v"),
        ("sdpa", "    q, k, v = data\n    return torch.nn.functional.scaled_dot_product_attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)).squeeze(0)"),
        ("buggy_no_scale", "    q, k, v = data\n    scores = q @ k.T\n    return torch.softmax(scores, dim=-1) @ v"),
        ("flash_style", "    q, k, v = data\n    scale = q.shape[-1] ** -0.5\n    return torch.softmax((q @ k.T) * scale, dim=-1) @ v"),
        ("loop_attend", "    q, k, v = data\n    seq, d = q.shape\n    out = torch.zeros_like(v)\n    for i in range(seq):\n        s = (q[i] @ k.T) / (d ** 0.5)\n        out[i] = torch.softmax(s, dim=-1) @ v\n    return out"),
    ],
    "sum_reduce_2d": [
        ("sum", "    x, dim = data\n    return x.sum(dim=dim)"),
        ("loop", "    x, dim = data\n    if dim == 0:\n        out = torch.zeros(x.shape[1], device=x.device, dtype=x.dtype)\n        for r in x:\n            out += r\n        return out\n    out = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)\n    for i in range(x.shape[0]):\n        out[i] = x[i].sum()\n    return out"),
        ("buggy_wrong_dim", "    x, dim = data\n    return x.sum(dim=1 - dim)"),
        ("keepdim_style", "    x, dim = data\n    return x.sum(dim=dim, keepdim=True).squeeze(dim)"),
        ("double_accum", "    x, dim = data\n    return x.double().sum(dim=dim).to(x.dtype)"),
    ],
    "relu": [
        ("relu", "    x = data\n    return torch.relu(x)"),
        ("clamp_min0", "    x = data\n    return x.clamp(min=0)"),
        ("where", "    x = data\n    return torch.where(x > 0, x, torch.zeros_like(x))"),
        ("buggy_clamp_max0", "    x = data\n    return x.clamp(max=0)"),
    ],
    "cumsum_1d": [
        ("cumsum", "    x = data\n    return torch.cumsum(x, dim=0)"),
        ("loop_cumsum", "    x = data\n    out = torch.zeros_like(x)\n    acc = 0.0\n    for i in range(x.shape[0]):\n        acc = acc + x[i]\n        out[i] = acc\n    return out"),
        ("buggy_diff", "    x = data\n    return torch.diff(x, prepend=torch.zeros(1, device=x.device, dtype=x.dtype))"),
    ],
    "transpose_2d": [
        ("t", "    x = data\n    return x.t()"),
        ("transpose", "    x = data\n    return x.transpose(0, 1)"),
        ("permute", "    x = data\n    return x.permute(1, 0)"),
        ("buggy_diag", "    x = data\n    return torch.diag(x.flatten()[:min(x.shape)])"),
    ],
    "maxpool_rows": [
        ("maxpool1d", "    x, k = data\n    return torch.nn.functional.max_pool1d(x.unsqueeze(0), kernel_size=k).squeeze(0)"),
        ("unfold_max", "    x, k = data\n    return x.unfold(1, k, 1).max(dim=-1).values"),
        ("loop_pool", "    x, k = data\n    cols = x.shape[1] - x.shape[1] % k\n    out = torch.zeros((x.shape[0], cols // k), device=x.device, dtype=x.dtype)\n    for j in range(0, cols, k):\n        out[:, j // k] = x[:, j:j+k].max(dim=1).values\n    return out"),
        ("buggy_avg_pool", "    x, k = data\n    return torch.nn.functional.avg_pool1d(x.unsqueeze(0), kernel_size=k).squeeze(0)"),
    ],
    "rmsnorm": [
        ("ref", "    x, w, eps = data\n    ms = (x * x).mean()\n    return x / torch.sqrt(ms + eps) * w"),
        ("pow_half", "    x, w, eps = data\n    return x * torch.rsqrt((x * x).mean() + eps) * w"),
        ("buggy_mean_subtract", "    x, w, eps = data\n    mu = x.mean()\n    var = (x - mu).var(unbiased=False)\n    return (x - mu) / torch.sqrt(var + eps) * w"),
    ],
    "swiglu": [
        ("silu_mul", "    x1, x2 = data\n    return torch.nn.functional.silu(x1) * x2"),
        ("sigmoid_form", "    x1, x2 = data\n    return x1 * torch.sigmoid(x1) * x2"),
        ("buggy_gelu", "    x1, x2 = data\n    return torch.nn.functional.gelu(x1) * x2"),
    ],
    "ternary_matmul": [
        ("matmul", "    x, w = data\n    return x @ w.T"),
        ("mask_decompose", "    x, w = data\n    pos = (w > 0).to(x.dtype)\n    neg = (w < 0).to(x.dtype)\n    return x @ (pos - neg).T"),
        ("einsum", "    x, w = data\n    return torch.einsum('mk,nk->mn', x, w)"),
        ("buggy_no_transpose", "    x, w = data\n    return x @ w"),
    ],
    "int4_dequant_matmul": [
        ("ref_dequant", "    x, q, scales = data\n    g = scales.shape[1]\n    w = (q.float() - 7.5).repeat_interleave(g, dim=1)[:, :q.shape[1]] * scales.repeat_interleave(g, dim=1)[:, :q.shape[1]]\n    return x @ w.T"),
        ("view_dequant", "    x, q, scales = data\n    g = scales.shape[1]\n    w = (q.float().view(q.shape[0], -1, g) - 7.5) * scales.unsqueeze(-1)\n    w = w.reshape(q.shape[0], -1)\n    return x @ w.T"),
        ("buggy_no_offset", "    x, q, scales = data\n    g = scales.shape[1]\n    w = q.float().repeat_interleave(g, dim=1)[:, :q.shape[1]] * scales.repeat_interleave(g, dim=1)[:, :q.shape[1]]\n    return x @ w.T"),
    ],
    "pack_nibbles": [
        ("shift_or", "    x = data\n    if x.shape[0] % 2:\n        x = torch.cat([x, torch.zeros(1, dtype=x.dtype, device=x.device)])\n    return (x[0::2].to(torch.uint8) << 4) | x[1::2].to(torch.uint8)"),
        ("mul_add", "    x = data\n    if x.shape[0] % 2:\n        x = torch.cat([x, torch.zeros(1, dtype=x.dtype, device=x.device)])\n    return x[0::2].to(torch.uint8) * 16 + x[1::2].to(torch.uint8)"),
        ("buggy_swapped", "    x = data\n    if x.shape[0] % 2:\n        x = torch.cat([x, torch.zeros(1, dtype=x.dtype, device=x.device)])\n    return (x[1::2].to(torch.uint8) << 4) | x[0::2].to(torch.uint8)"),
    ],
}

HEADER = "import torch\nfrom task import input_t, output_t\n\nTEST_DEVICE = \"{device}\"\n\n\n"


def family_of(case: str) -> str:
    return case.rsplit("_train", 1)[0].rsplit("_holdout", 1)[0]


def candidate_sources(case: str, seed: int) -> list[tuple[str, str]]:
    """All (label, source) candidates for a case, deterministically shuffled by seed."""
    fam = family_of(case)
    variants = VARIANTS.get(fam)
    if not variants:
        raise ValueError(f"no mutation variants for family {fam!r} (case {case})")
    rng = random.Random(seed)
    order = list(variants)
    rng.shuffle(order)
    return [(label, HEADER.format(device="cuda") + f"def custom_kernel(data):\n{body}\n") for label, body in order]


def build_trajectory(case_dir: Path, seed: int, max_turns: int = 3,
                     sandbox=None, verifier=None, rng_seed: int | None = None) -> dict[str, Any]:
    """Run candidates through the verifier; record up to max_turns attempts.
    ``seed`` is the trajectory's dataset seed (shard key); ``rng_seed`` only shuffles candidates."""
    import yaml

    case = case_dir.name
    if sandbox is None:
        sandbox = build_sandbox("local", memory_limit_mb=32768)
    if verifier is None:
        verifier = get_verifier("kernel_compile_run")
    task_yml = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
    cands = candidate_sources(case, rng_seed if rng_seed is not None else seed)
    turns: list[dict[str, Any]] = []
    solved = False
    for label, source in cands[:max_turns]:
        try:
            vr = verifier({"source": source}, {"sandbox": sandbox, "case_dir": str(case_dir)})
            turns.append({"label": label, "source": source, "passed": vr.passed,
                          "score": vr.score, "details": vr.details})
            if vr.passed:
                solved = True
                break
        except Exception as e:  # a sandbox crash is a failed turn, not a dead run
            turns.append({"label": label, "source": source, "passed": False, "score": 0.0,
                          "details": {"error": f"{type(e).__name__}: {e}"}})
    return {"case": case, "seed": seed, "origin": "procedural_mutation", "turns": turns, "solved": solved}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True, help="root with case directories")
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, default=Path("/tmp/proc"))
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--flush-every", type=int, default=25)
    ap.add_argument("--flush-repo", default="")
    ap.add_argument("--out-name", default="")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    cases = sorted(p for p in args.data.iterdir() if (p / "task.yml").is_file())
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    cases = cases[: args.limit]

    sandbox = build_sandbox("local", memory_limit_mb=32768)
    verifier = get_verifier("kernel_compile_run")
    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / (args.out_name or f"pending-proc-{args.seed}.jsonl")

    n = 0
    if args.flush_repo and args.out_name:
        # resume across preemptions: re-upload from the remote file's line count
        try:
            from huggingface_hub import hf_hub_download
            prev = hf_hub_download(args.flush_repo, args.out_name, repo_type="dataset")
            existing = Path(prev).read_text(encoding="utf-8").splitlines()
            with open(out_path, "w", encoding="utf-8") as fh:
                for line in existing:
                    fh.write(line + "\n")
            n = len(existing)
            print(f"resuming from {n} existing trajectories", flush=True)
        except Exception:
            pass
    with open(out_path, "a", encoding="utf-8") as fh:
        for i, case_dir in enumerate(cases):
            traj = build_trajectory(case_dir, args.seed, args.max_turns, sandbox, verifier, rng_seed=args.seed * 1000 + i)
            fh.write(json.dumps(traj, sort_keys=True) + "\n")
            n += 1
            if n % args.flush_every == 0:
                fh.flush()
                if args.flush_repo:
                    api = HfApi()
                    api.create_repo(repo_id=args.flush_repo, repo_type="dataset", exist_ok=True, private=True)
                    api.upload_file(path_or_fileobj=str(out_path), path_in_repo=out_path.name,
                                    repo_id=args.flush_repo, repo_type="dataset",
                                    commit_message=f"proc flush {n} trajectories")
                print(f"flushed {n} trajectories", flush=True)
    print(f"done: {n} trajectories ({sum(1 for _ in open(out_path, encoding='utf-8'))} lines in {out_path})")


if __name__ == "__main__":
    main()
