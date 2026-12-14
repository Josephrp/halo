"""Procedural verifier registry for the Halo competition tracks.

Every reward/eval in the tracks goes through a verifier registered here. A verifier is a pure
function (payload, context) -> VerifierResult; it never calls an LLM. Verifiers are published both
as primeintellect/verifiers rubrics and as halo.environments tasks (see kernel_env_bundle /
ws env), and each must pass its own adversarial test suite (tests/cpu) before use.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from halo.environments.tasks.coding.kernels import run_kernel_verifier
from halo.environments.tasks.coding.verifier_registry import (
    VerifierFn,
    VerifierResult,
    get_verifier as _get,
    register_verifier as _register,
    verifier_names,
)

# The registry lives in halo so verifiers ship as halo environments; this module registers the
# competition's verifiers into it and re-exports the decorator/getter under the old names.
register = _register
get = _get
get_verifier = _get  # halo-registry name
names = verifier_names


@register("payload_decode")
def payload_decode(payload: dict[str, Any], context: dict[str, Any]) -> VerifierResult:
    """Verify an emitted quantized-weight payload against the reference encoder.

    payload: {"config": {...}, "blocks": [{"scale": s, "q": [...]}]}
    context: {"chunk": [...256 floats...], "reference": [...256 floats...] (fake-quantized)}
    """
    chunk = context["chunk"]
    reference = context["reference"]
    blocks = payload.get("blocks", [])
    q_all = [q for b in blocks for q in b.get("q", [])]
    if len(q_all) != len(chunk):
        return VerifierResult(False, 0.0, {"reason": f"payload covers {len(q_all)} values, expected {len(chunk)}"})
    bits = payload.get("config", {}).get("bits", 4)
    levels = 2 ** (bits - 1)
    if any(not (-levels <= q <= levels - 1) for q in q_all):
        return VerifierResult(False, 0.0, {"reason": "q outside valid levels"})
    decoded = [q * b["scale"] for b in blocks for q in b["q"]]
    num = math.sqrt(sum((d - r) ** 2 for d, r in zip(decoded, reference, strict=True)))
    den = math.sqrt(sum(r * r for r in reference)) or 1.0
    rel = num / den
    return VerifierResult(rel <= 1e-3, max(0.0, 1.0 - rel), {"rel_err": rel})


@register("kernel_compile_run")
def kernel_compile_run(payload: dict[str, Any], context: dict[str, Any]) -> VerifierResult:
    """Verify a kernel source compiles, runs, and matches the reference output.

    payload: {"source": "...python/triton code..."}
    context: {"case_dir": str, "sandbox": callable} — the sandbox grader from teacher_gen.
    """
    source = payload.get("source", "")
    if "def custom_kernel" not in source:
        return VerifierResult(False, 0.0, {"reason": "no custom_kernel defined"})
    case_dir = Path(context["case_dir"])
    task_yml = yaml.safe_load((case_dir / "task.yml").read_text(encoding="utf-8"))
    verdict, reward = run_kernel_verifier(
        context["sandbox"], submission=source,
        task_py=(case_dir / "task.py").read_text(encoding="utf-8"),
        task_yml=yaml.safe_dump(task_yml),
        reference_src=(case_dir / "reference.py").read_text(encoding="utf-8"),
        timeout=120.0,
    )
    return VerifierResult(bool(verdict.get("all_pass")), float(reward), verdict)
