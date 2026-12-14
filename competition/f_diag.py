import json
import sys
import math

import numpy as np


def quantize_block_codes(w, bits, block, pin):
    w = np.asarray(w, dtype=np.float32)
    levels = 2 ** (bits - 1)
    flat = w.reshape(-1)
    qs, scales = [], []
    for start in range(0, flat.shape[0], block):
        chunk = flat[start : start + block]
        amax = float(np.max(np.abs(chunk))) or 1.0
        scale = amax / levels
        q = np.clip(np.round(chunk / scale), -levels, levels - 1)
        if pin and bits > 2:
            q = np.where(q <= -levels, -levels + 1, q)
            q = np.where(q >= levels - 1, levels - 2, q)
            scale = amax / (levels - 1)
        qs.append([int(v) for v in q])
        scales.append(scale)
    return qs, scales


path = r"C:\Users\claud\scratchpad-ref\scan\ab_f_final_emitted.jsonl"
lines = open(path, encoding="utf-8").read().splitlines()
rows = [json.loads(l) for l in lines if json.loads(l)["arm"] == "adapter"]
print("adapter rows:", len(rows))
tot_q = tot_match = 0
rels_real, rels_fake = [], []
scale_match = 0
for e in rows:
    p = e["payload"]
    chunk = e["chunk"]
    if "blocks" not in p:
        print("NOBLOCKS", e["block_id"], str(p)[:80])
        continue
    q_all = [q for b in p["blocks"] for q in b.get("q", [])]
    ref_q, ref_s = quantize_block_codes(chunk, 4, 64, True)
    ref_flat = [q for b in ref_q for q in b]
    if len(q_all) != len(chunk):
        print("LENMISMATCH", e["block_id"], len(q_all), "vs", len(chunk))
        continue
    tot_q += len(q_all)
    tot_match += sum(1 for a, b in zip(q_all, ref_flat) if a == b)
    emit_s = [b["scale"] for b in p["blocks"]]
    scale_match += sum(1 for a, b in zip(emit_s, ref_s) if abs(a - b) < 1e-12)
    dec = [q * b["scale"] for b in p["blocks"] for q in b["q"]]
    num = math.sqrt(sum((d - r) ** 2 for d, r in zip(dec, chunk)))
    den = math.sqrt(sum(r * r for r in chunk)) or 1
    rels_real.append(num / den)
    fq = np.array([q * s for q, s in zip(ref_flat, np.repeat(ref_s, 64))], dtype=np.float64)
    num2 = math.sqrt(sum((d - r) ** 2 for d, r in zip(dec, fq)))
    den2 = math.sqrt(sum(r * r for r in fq)) or 1
    rels_fake.append(num2 / den2)

print("q exact-match rate vs reference codes: %.4f (%d/%d)" % (tot_match / tot_q, tot_match, tot_q))
print("scale exact-match: %d/%d blocks" % (scale_match, 4 * len(rels_real)))
print("rel vs REAL chunk: mean %.4f max %.4f" % (sum(rels_real) / len(rels_real), max(rels_real)))
print("rel vs FAKE-QUANT reference: mean %.6f max %.6f" % (sum(rels_fake) / len(rels_fake), max(rels_fake)))
print("valid under tol 1e-3 vs fake-ref: %d/%d" % (sum(1 for r in rels_fake if r <= 1e-3), len(rels_fake)))
