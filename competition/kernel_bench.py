"""Time the full and the cheap proxy kernel verifier on a few submitted kernels.

Generates a few procedural cases, writes several submission variants (reference,
broken, wrong-but-runs, slow python loop), and times each verifier run in its own
sandbox session. Prints one JSON line per measurement plus a summary, so selective
auditing can price the proxy against the full grid. Runs on GPU when the sandbox
backend has one (device=cuda cases).
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import yaml

from competition.kernelgen import generate_case
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.kernels import run_kernel_verifier

SUBMISSIONS = {
    "reference": "from reference import ref_kernel\n\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n",
    "broken": "import torch\n\n\ndef custom_kernel(data):\n    return torch.zeros_like(data[0] if isinstance(data, tuple) else data)\n",
    "syntax_error": "def custom_kernel(data)\n    return data\n",
    "slow_loop": (
        "import torch\n\n\ndef custom_kernel(data):\n"
        "    a, b = data\n    out = torch.empty_like(a)\n"
        "    for i in range(a.numel()):\n        out[i] = a[i] + b[i]\n    return out\n"
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 4096, 16384, 65536])
    parser.add_argument("--proxy-tests", type=int, default=1)
    parser.add_argument("--sandbox-backend", default="local")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()

    root = Path(tempfile.mkdtemp(prefix="kernel-bench-"))
    sandbox = build_sandbox(args.sandbox_backend, memory_limit_mb=32768)
    rows = []
    for i in range(args.cases):
        case_dir = generate_case(root, ["vec_add", "matmul_small", "softmax_rows"][i % 3], f"bench{i}",
                                 seed=5000 + i, device=args.device, sizes=args.sizes)
        task_yml = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
        proxy_yml = dict(task_yml, tests=task_yml["tests"][: args.proxy_tests], benchmarks=task_yml["benchmarks"][:1])
        for name, source in SUBMISSIONS.items():
            files = {
                "reference.py": (case_dir / "reference.py").read_text(encoding="utf-8"),
                "task.py": (case_dir / "task.py").read_text(encoding="utf-8"),
                "task.yml": yaml.safe_dump(task_yml),
                "task_proxy.yml": yaml.safe_dump(proxy_yml),
                "submission.py": source,
            }
            full, full_s = run_kernel_verifier(sandbox, files, "task.yml", args.timeout)
            proxy, proxy_s = run_kernel_verifier(sandbox, files, "task_proxy.yml", args.timeout)
            rows.append({
                "case": case_dir.name, "submission": name,
                "full_pass": full["all_pass"], "full_speedup": round(full["geom_speedup"], 3),
                "full_seconds": round(full_s, 3), "full_error": full["error"],
                "proxy_pass": proxy["all_pass"], "proxy_speedup": round(proxy["geom_speedup"], 3),
                "proxy_seconds": round(proxy_s, 3), "proxy_error": proxy["error"],
            })
            sys.stdout.write(json.dumps(rows[-1]) + "\n")
            sys.stdout.flush()
    full_total = sum(r["full_seconds"] for r in rows)
    proxy_total = sum(r["proxy_seconds"] for r in rows)
    sys.stdout.write(json.dumps({
        "summary": {
            "measurements": len(rows),
            "full_total_seconds": round(full_total, 3),
            "proxy_total_seconds": round(proxy_total, 3),
            "proxy_over_full_ratio": round(proxy_total / max(full_total, 1e-9), 4),
        }
    }) + "\n")


if __name__ == "__main__":
    main()
