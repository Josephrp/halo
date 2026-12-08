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


@register("payload_match_rate")
def payload_match_rate(payload: dict[str, Any], context: dict[str, Any]) -> VerifierResult:
    """Fraction of emitted q codes exactly equal to the reference quantizer's codes.

    payload: {"config": {...}, "blocks": [{"scale": s, "q": [...]}]}
    context: {"chunk": [...], "bits": int, "block": int, "pin": bool}
    """
    import numpy as np

    chunk = np.asarray(context["chunk"], dtype=np.float32)
    bits = int(context.get("bits", payload.get("config", {}).get("bits", 4)))
    block = int(context.get("block", payload.get("config", {}).get("block", 64)))
    pin = bool(context.get("pin", payload.get("config", {}).get("pin", True)))
    levels = 2 ** (bits - 1)
    ref: list[int] = []
    flat = chunk.reshape(-1)
    for start in range(0, flat.shape[0], block):
        c = flat[start : start + block]
        amax = float(np.max(np.abs(c))) or 1.0
        q = np.clip(np.round(c / (amax / levels)), -levels, levels - 1)
        if pin and bits > 2:
            q = np.where(q <= -levels, -levels + 1, q)
            q = np.where(q >= levels - 1, levels - 2, q)
        ref.extend(int(v) for v in q)
    q_all = [q for b in payload.get("blocks", []) for q in b.get("q", [])]
    if len(q_all) != len(ref):
        return VerifierResult(False, 0.0, {"reason": f"payload covers {len(q_all)} values, expected {len(ref)}"})
    rate = sum(1 for a, b in zip(q_all, ref) if a == b) / len(ref)
    return VerifierResult(rate == 1.0, rate, {"match_rate": rate})


@register("payload_correct")
def payload_correct(payload: dict[str, Any], context: dict[str, Any]) -> VerifierResult:
    """Procedural corrector as a verifier: clip q to range, recompute optimal per-block scale,
    and score the corrected payload's rel err vs the real chunk.

    context: {"chunk": [...], "bits": int, "block": int, "tol": float (default 0.05)}
    """
    import numpy as np

    chunk = np.asarray(context["chunk"], dtype=np.float64)
    bits = int(context.get("bits", payload.get("config", {}).get("bits", 4)))
    block = int(context.get("block", payload.get("config", {}).get("block", 64)))
    tol = float(context.get("tol", 0.05))
    levels = 2 ** (bits - 1)
    q_all = [q for b in payload.get("blocks", []) for q in b.get("q", [])]
    dec = []
    qi = 0
    for start in range(0, len(chunk), block):
        cb = chunk[start : start + block]
        qb = q_all[qi : qi + block]
        qi += block
        if not qb:
            break
        qb = [min(levels - 1, max(-levels, int(round(q)))) for q in qb]
        amax = float(np.max(np.abs(cb))) or 1.0
        dec.extend(q * (amax / (levels - 1)) for q in qb)
    dec = np.asarray(dec[: len(chunk)])
    n = len(dec)
    num = math.sqrt(float(np.sum((dec - chunk[:n]) ** 2)))
    den = math.sqrt(float(np.sum(chunk[:n] ** 2))) or 1.0
    rel = num / den
    return VerifierResult(rel <= tol, max(0.0, 1.0 - rel), {"rel_err": rel, "corrected": True})
