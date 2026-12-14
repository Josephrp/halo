"""Materialize functional model artifacts from the F (bit-writer) and W (kernel-writer) outputs.

Run inside a Daytona GPU sandbox booted from the halo-ft-fleet snapshot, from /workspace:

  python -m competition.daytona_materialize materialize --tag v2_final \
      [--emitted ab_f_v2_final_emitted.jsonl] [--variant with_scale] \
      [--out Tonic/halo-ws-f-materialized-v2]
  python -m competition.daytona_materialize merge --adapter Tonic/halo-kernel-w-sft-fast \
      [--subfolder checkpoint-596] [--out Tonic/halo-kernel-w-sft-fast-merged]

materialize: decode the F model's emitted bit payloads for the 24 sampled weight blocks,
write them back into the base model's tensors, save the FULL reconstructed model, prove it
is functional (sanity generation + chunked perplexity head-to-head vs the original base on
the same holdout text), and upload model + metrics.

merge: merge a W LoRA adapter into its base and upload the FULL model (entire artifact).

Both upload compliant competition cards. HF_TOKEN must be in env.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
AB_DATASET = "Tonic/halo-ws-f-ab"
BITS, BLOCK = 4, 64
CHUNK = 256  # values per sampled block

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("materialize")


def _hf():
    from huggingface_hub import HfApi, hf_hub_download, upload_file, upload_folder, snapshot_download
    return HfApi(), hf_hub_download, upload_file, upload_folder, snapshot_download


def _pick_payload(row: dict, variant: str):
    """Return (payload, chunk) from either the old format (row['payload']) or the v2
    format (row['variants'][variant]['emitted'] parsed)."""
    from competition.ws_ab import parse_payload
    if "payload" in row and row["payload"]:
        return row["payload"], row["chunk"]
    v = row.get("variants", {}).get(variant) or row.get("variants", {}).get("baseline_4k")
    if v and v.get("emitted"):
        return parse_payload(v["emitted"]), row["chunk"]
    raise ValueError(f"no payload in row {row.get('block_id')}")


def _decode(payload: dict, chunk: list[float]) -> tuple[list[float], float]:
    """Honest decode with the EMITTED scales (what the F model actually wrote):
    clip codes to the valid range, dequantize q*scale, report rel err vs the real chunk."""
    import numpy as np
    from competition.ws_ab import payload_rel_err
    levels = 2 ** (BITS - 1)
    blocks = payload.get("blocks", [])
    dec = []
    for b in blocks:
        scale = float(b["scale"])
        for q in b.get("q", []):
            dec.append(min(levels - 1, max(-levels, int(round(q)))) * scale)
    rel = payload_rel_err(payload, chunk, BITS)
    return dec[: len(chunk)], float(rel)


def materialize(tag: str, emitted_names: list[str], variant: str, out_repo: str) -> dict:
    import numpy as np
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    _, hf_hub_download, upload_file, upload_folder, snapshot_download = _hf()

    # 1. fetch emitted rows: UNION over every file that exists (best decode per block wins)
    rows = []
    used = []
    for name in emitted_names:
        try:
            p = hf_hub_download(AB_DATASET, name, repo_type="dataset")
            rows.extend(json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip())
            used.append(name)
        except Exception:
            continue
    if not rows:
        raise RuntimeError(f"none of {emitted_names} exist in {AB_DATASET} yet")
    log.info("materialize %s: %d rows from %d files %s (variant=%s)", tag, len(rows), len(used), used, variant)

    # 2. best decode per block_id
    decoded: dict[str, tuple[str, int, list[float], float]] = {}
    for r in rows:
        if r.get("arm") not in (None, "adapter"):
            continue
        try:
            payload, chunk = _pick_payload(r, variant)
            vals, rel = _decode(payload, chunk)
        except Exception as e:
            log.warning("block %s undecodable: %s", r.get("block_id"), e)
            continue
        bid = r["block_id"]
        if bid not in decoded or rel < decoded[bid][3]:
            decoded[bid] = (r["layer"] if "layer" in r else bid.rsplit("#", 1)[0],
                            int(bid.rsplit("#", 1)[1]), vals, rel)
    log.info("decoded %d/%d blocks", len(decoded), len({r['block_id'] for r in rows}))
    rels = [v[3] for v in decoded.values()]
    summary = {"n_blocks": len(decoded), "mean_rel_err": sum(rels) / max(1, len(rels)),
               "max_rel_err": max(rels) if rels else None,
               "pass_5pct": sum(1 for r in rels if r <= 0.05) / max(1, len(rels)),
               "emitted_files": used, "variant": variant}

    # 3. write decoded values into the base model's safetensors
    snap = snapshot_download(MODEL)
    tensors: dict[str, torch.Tensor] = {}
    files = sorted(Path(snap).glob("*.safetensors"))
    for f in files:
        with safe_open(str(f), framework="pt") as sf:
            for name in sf.keys():
                tensors[name] = sf.get_tensor(name)
    n_written = 0
    for bid, (layer, off, vals, rel) in decoded.items():
        if layer not in tensors:
            log.warning("tensor %s not found, skip", layer)
            continue
        t = tensors[layer]
        flat = t.reshape(-1)
        arr = torch.tensor(vals, dtype=torch.float32)
        flat[off : off + len(vals)] = arr.to(flat.dtype)
        n_written += 1
    log.info("wrote %d blocks into base tensors", n_written)

    out_dir = Path(f"/tmp/mat-{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # save sharded like the original
    shards: dict[str, dict[str, torch.Tensor]] = {}
    for f in files:
        shard = {}
        with safe_open(str(f), framework="pt") as sf:
            for name in sf.keys():
                shard[name] = tensors[name].contiguous()
        shards[f.name] = shard
    for name, shard in shards.items():
        save_file(shard, str(out_dir / name), metadata={"format": "pt"})

    # 4. copy config/tokenizer files
    import shutil
    for pat in ("*.json", "*.txt", "*.model", "*.jinja"):
        for f in Path(snap).glob(pat):
            if f.name not in shards and not f.name.endswith(".safetensors"):
                shutil.copy(f, out_dir / f.name)

    # 5. functional proof: load, sanity-generate, chunked ppl head-to-head vs base
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(str(out_dir), torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    log.info("sanity generation: %s", gen[:200].replace("\n", " "))

    # chunked ppl on a fixed holdout text, base vs materialized, same chunks
    holdout = ("The transformer architecture relies on self-attention. " * 400)
    ids = tok(holdout, return_tensors="pt")["input_ids"][0].tolist()

    def chunked_ppl(m) -> float:
        import torch as _t
        n, chunk, losses = len(ids), 512, []
        with _t.no_grad():
            for s in range(0, n - 1, chunk):
                seg = ids[s : min(s + chunk + 1, n)]
                inp = _t.tensor([seg], device=m.device)
                out = m(input_ids=inp)
                # shift for next-token loss
                logits = out.logits[0, :-1]
                tgt = inp[0, 1:]
                loss = _t.nn.functional.cross_entropy(logits.float(), tgt)
                losses.append(float(loss) * (len(tgt)))
        return math.exp(sum(losses) / max(1, sum(min(chunk, n - 1 - s) for s in range(0, n - 1, chunk))))

    ppl_mat = chunked_ppl(model)
    del model
    import torch as _t
    _t.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=_t.bfloat16, device_map="auto")
    base.eval()
    ppl_base = chunked_ppl(base)
    log.info("ppl base=%.4f materialized=%.4f", ppl_base, ppl_mat)
    summary["ppl_base"] = ppl_base
    summary["ppl_materialized"] = ppl_mat
    summary["sanity_generation_ok"] = bool(gen.strip())

    # 6. upload model with compliant card + metrics
    readme = f"""---
base_model: {MODEL}
library_name: transformers
license: apache-2.0
tags: [halo-competition, whitecircle-halo-competition, weight-space]
---

# halo-ws-f-materialized-{tag} (F artifact: functional model rebuilt from emitted bits)

Full {MODEL} whose 24 sampled weight blocks (256 float32 values each, 4-bit quantized
payloads) were emitted by the F bit-writer model and decoded back into the weights
(`competition/daytona_materialize.py materialize`, Daytona RTX 4090, source rows
`{", ".join(used)}` in `Tonic/halo-ws-f-ab`). All other weights are the untouched base.

Produced for the **White Circle Halo Competition** (track `ft-hf`, model {MODEL},
cutoff Dec 10, 2026). Team lead: @Josephrp.
Metrics: {json.dumps(summary)}
Eval: `python -m competition.ws_ab` / ppl head-to-head in `Tonic/halo-ws-f-ab/materialize_{tag}.json`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    api = _hf()[0]
    api.create_repo(out_repo, exist_ok=True, private=False, repo_type="model")
    upload_folder(repo_id=out_repo, folder_path=str(out_dir), repo_type="model",
                  commit_message=f"F materialized artifact {tag}")
    upload_file(path_or_fileobj=json.dumps({"tag": tag, "model": out_repo, **summary}, indent=1).encode(),
                path_in_repo=f"materialize_{tag}.json", repo_id=AB_DATASET, repo_type="dataset",
                commit_message=f"materialize {tag} metrics")
    log.info("uploaded %s and metrics", out_repo)
    return {"tag": tag, "out": out_repo, **summary}


def merge(tag: str, adapter_repo: str, subfolder: str, out_repo: str, wait_minutes: int = 360) -> dict:
    """Merge a W LoRA adapter into the base and upload the entire (full-weight) model.
    Waits up to wait_minutes for the adapter repo/subfolder to appear on HF."""
    import time as _time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    _, _, upload_file, upload_folder, _ = _hf()
    api = _hf()[0]
    log.info("merge %s: %s/%s -> %s", tag, adapter_repo, subfolder or "(root)", out_repo)
    from huggingface_hub import hf_hub_download
    deadline = _time.time() + wait_minutes * 60
    while True:
        try:
            if subfolder:
                hf_hub_download(adapter_repo, f"{subfolder}/adapter_config.json", repo_type="model")
            else:
                hf_hub_download(adapter_repo, "adapter_config.json", repo_type="model")
            break
        except Exception:
            pass
        if _time.time() > deadline:
            raise RuntimeError(f"adapter {adapter_repo}/{subfolder} never appeared")
        log.info("waiting for %s/%s ...", adapter_repo, subfolder)
        _time.sleep(60)
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, adapter_repo, subfolder=subfolder or None)
    merged = model.merge_and_unload()
    out_dir = Path(f"/tmp/merge-{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tok.save_pretrained(str(out_dir))
    readme = f"""---
base_model: {MODEL}
library_name: transformers
license: apache-2.0
tags: [halo-competition, whitecircle-halo-competition, kernel-sft]
---

# {out_repo.split('/')[-1]} (W artifact: entire merged model)

Full merged model: {MODEL} + LoRA adapter `{adapter_repo}`
{f"(subfolder `{subfolder}`)" if subfolder else ""} merged into the base weights
(`competition/daytona_materialize.py merge`, Daytona). The adapter was trained with Halo
on verified kernel-writing trajectories (`Tonic/halo-kernel-traj-v2`).

Produced for the **White Circle Halo Competition** (track `ft-hf`, model {MODEL},
cutoff Dec 10, 2026). Team lead: @Josephrp.
Eval: `python -m competition.eval_kernel --base_url <server>/v1 --model <name> --holdout 4 --seed 64122`.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    api.create_repo(out_repo, exist_ok=True, private=False, repo_type="model")
    upload_folder(repo_id=out_repo, folder_path=str(out_dir), repo_type="model",
                  commit_message=f"W merged full model {tag}")
    log.info("uploaded %s", out_repo)
    return {"tag": tag, "out": out_repo, "adapter": adapter_repo, "subfolder": subfolder}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("materialize")
    m.add_argument("--tag", required=True)
    m.add_argument("--emitted", default="ab_f_v2_final_emitted.jsonl,ab_f_final_emitted.jsonl")
    m.add_argument("--variant", default="with_scale")
    m.add_argument("--out", default="Tonic/halo-ws-f-materialized-v2")
    g = sub.add_parser("merge")
    g.add_argument("--tag", required=True)
    g.add_argument("--adapter", required=True)
    g.add_argument("--subfolder", default="")
    g.add_argument("--out", required=True)
    g.add_argument("--wait-minutes", type=int, default=360)
    a = ap.parse_args()
    if a.cmd == "materialize":
        print(materialize(a.tag, a.emitted.split(","), a.variant, a.out))
    else:
        print(merge(a.tag, a.adapter, a.subfolder, a.out, a.wait_minutes))
