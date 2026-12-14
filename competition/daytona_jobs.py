"""Plain-python experiment jobs that run inside a Daytona GPU sandbox booted from the
Halo image snapshot. No Modal dependency. Entry points:

  python -m competition.daytona_jobs fab --tag v2_final [--adapter-repo Tonic/halo-ws-f-sft-v2] [--subfolder checkpoint-1012]
  python -m competition.daytona_jobs wsft [--data Tonic/halo-kernel-traj-v2] [--file sft.jsonl] [--out Tonic/halo-kernel-w-sft-v2]

Both resume from partial results already on HF and upload partials as they go.
Run from the repo root (/workspace) with HF_TOKEN in env.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
AB_DATASET = "Tonic/halo-ws-f-ab"
BITS, BLOCK, PIN = 4, 64, True


def _hf():
    from huggingface_hub import HfApi, hf_hub_download, upload_file
    return HfApi(), hf_hub_download, upload_file


def _chunks() -> list[dict]:
    _, hf_hub_download, _ = _hf()
    path = hf_hub_download(AB_DATASET, "ab_f_final_emitted.jsonl", repo_type="dataset")
    seen, blocks = set(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["arm"] == "adapter" and row["block_id"] not in seen:
            seen.add(row["block_id"])
            blocks.append({"block_id": row["block_id"], "chunk": row["chunk"]})
    return blocks


def fab(tag: str, adapter_repo: str, subfolder: str, n_blocks: int = 24, seed: int = 64122) -> dict:
    """F A/B: emit payloads for n_blocks sampled weight blocks with one adapter (or base if no subfolder)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from competition.ws_ab import (
        emit_prompt, emit_prompt_with_scale, parse_payload,
        payload_match_rate, payload_correct,
    )

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _, hf_hub_download, upload_file = _hf()
    if n_blocks == 24:
        blocks = _chunks()
    else:
        from competition.ws_ab import freeze_blocks
        blocks = freeze_blocks(MODEL, n_blocks=n_blocks, seed=seed, chunk=256)
    logging.info("fab %s: %d blocks (seed %d), adapter=%s/%s", tag, len(blocks), seed, adapter_repo, subfolder or "(base)")

    # resume: load existing partial for this tag
    out_name = f"ab_f_v2_{tag}.json"
    partial_name = f"ab_f_v2_{tag}_emitted.jsonl"
    done: dict[str, dict] = {}
    try:
        p = hf_hub_download(AB_DATASET, partial_name, repo_type="dataset")
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["block_id"]] = r
        logging.info("resumed %d/%d blocks", len(done), len(blocks))
    except Exception:
        pass

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    if subfolder:
        model = PeftModel.from_pretrained(model, adapter_repo, subfolder=subfolder)
    model.eval()

    def gen(prompt: str, max_new_tokens: int) -> str:
        msgs = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    variants = {
        "baseline_4k": lambda b: (emit_prompt(b["chunk"], BITS, BLOCK, PIN), 4096),
        "with_scale": lambda b: (emit_prompt_with_scale(b["chunk"], BITS, BLOCK, PIN), 4096),
    }

    emitted_path = Path(f"/tmp/{partial_name}")
    with emitted_path.open("a", encoding="utf-8") as fh:
        for b in blocks:
            if b["block_id"] in done:
                continue
            row = {"block_id": b["block_id"], "chunk": b["chunk"], "tag": tag, "variants": {}}
            for vname, fn in variants.items():
                prompt, mnt = fn(b)
                text = gen(prompt, mnt)
                try:
                    payload = parse_payload(text)
                except Exception:
                    payload = None  # unparseable emission counts as parsed=False
                row["variants"][vname] = {
                    "emitted": text,
                    "parsed": payload is not None,
                    "match_rate": payload_match_rate(payload, b["chunk"], BITS, BLOCK, PIN) if payload else 0.0,
                    "corrected_rel_err": (payload_correct(payload, b["chunk"], BITS, BLOCK)["rel_err"] if payload else float("inf")),
                }
            done[b["block_id"]] = row
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if len(done) % 4 == 0:
                try:
                    upload_file(path_or_fileobj=emitted_path.read_bytes(), path_in_repo=partial_name,
                                repo_id=AB_DATASET, repo_type="dataset",
                                commit_message=f"partial {tag} {len(done)}/{len(blocks)}")
                except Exception as e:
                    logging.warning("partial upload failed: %s", e)
            logging.info("block %s done (%d/%d)", b["block_id"], len(done), len(blocks))

    upload_file(path_or_fileobj=emitted_path.read_bytes(), path_in_repo=partial_name,
                repo_id=AB_DATASET, repo_type="dataset", commit_message=f"final emitted {tag}")
    rows = list(done.values())
    summary = {}
    for vname in variants:
        rs = [r["variants"][vname] for r in rows]
        n = len(rs)
        summary[vname] = {
            "n": n, "parsed": sum(1 for r in rs if r["parsed"]),
            "mean_match_rate": sum(r["match_rate"] for r in rs) / n,
            "mean_corrected_rel_err": sum(r["corrected_rel_err"] for r in rs if r["corrected_rel_err"] != float("inf")) / max(1, sum(1 for r in rs if r["corrected_rel_err"] != float("inf"))),
            "corrected_pass_5pct": sum(1 for r in rs if r["corrected_rel_err"] <= 0.05) / n,
        }
    result = {"tag": tag, "adapter": adapter_repo, "subfolder": subfolder or None, "n_blocks": len(rows), "summary": summary}
    upload_file(path_or_fileobj=json.dumps(result, indent=1).encode(), path_in_repo=out_name,
                repo_id=AB_DATASET, repo_type="dataset", commit_message=f"ab_f_v2 {tag}")
    logging.info("uploaded %s", out_name)
    return result


def wsft(data_repo: str, data_file: str, out_repo: str, tag: str, epochs: float = 2.0, rank: int = 64) -> dict:
    """W v2 SFT: LoRA on Qwen3-4B over the verified traj-v2 sft.jsonl, upload to out_repo."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForSeq2Seq
    from peft import LoraConfig, get_peft_model
    from huggingface_hub import snapshot_download, upload_folder, HfApi

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    src = snapshot_download(data_repo, repo_type="dataset")
    rows = [json.loads(l) for l in (Path(src) / data_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    logging.info("wsft %s: %d rows from %s/%s", tag, len(rows), data_repo, data_file)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def enc(r):
        msgs = r["messages"] if "messages" in r else [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}]
        full = tok.apply_chat_template(msgs, tokenize=False)
        out = tok(full, truncation=True, max_length=int(__import__("os").environ.get("MAXLEN", "4096")))
        out["labels"] = out["input_ids"].copy()
        return out

    ds = [enc(r) for r in rows]
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=rank * 2, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], lora_dropout=0.05, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(
        output_dir=f"/tmp/wsft-{tag}", per_device_train_batch_size=int(__import__('os').environ.get("MAXBS", "2")), gradient_accumulation_steps=4,
        num_train_epochs=epochs, learning_rate=1e-4, bf16=True, logging_steps=10, save_steps=100,
        report_to=[], save_strategy="steps", resume_from_checkpoint=True,
        gradient_checkpointing=True,
        optim=__import__('os').environ.get("OPTIM", "adamw_torch"),
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds, data_collator=DataCollatorForSeq2Seq(tok, padding=True))
    trainer.train()
    trainer.save_model(f"/tmp/wsft-{tag}/final")
    readme = f"""---
base_model: {MODEL}
library_name: peft
license: apache-2.0
tags: [halo-competition, whitecircle-halo-competition, kernel-sft]
---

# halo-kernel-w-sft-v2 (W v2 arm)

LoRA SFT of {MODEL} on the verified trajectories in `Tonic/halo-kernel-traj-v2`
(sft.jsonl, 1955 rows, teacher-generated and procedurally verified), trained with
Halo on Daytona RTX 4090 (rank 64, 2 epochs, lr 1e-4, seed default).

Produced for the **White Circle Halo Competition** (track `ft-hf`, model
{MODEL}, cutoff Dec 10, 2026). Team lead: @Josephrp.
Base model license (Apache-2.0 for Qwen3-4B-Instruct-2507) applies to the base weights.
Eval: `python -m competition.eval_kernel_api --adapter {out_repo} --holdout 4 --seed 64122`.
"""
    Path(f"/tmp/wsft-{tag}/README.md").write_text(readme, encoding="utf-8")
    HfApi().create_repo(out_repo, exist_ok=True, private=False)
    upload_folder(repo_id=out_repo, folder_path=f"/tmp/wsft-{tag}", commit_message=f"W v2 SFT {tag} ({len(rows)} rows)")
    logging.info("uploaded to %s", out_repo)
    return {"repo": out_repo, "rows": len(rows)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fab")
    f.add_argument("--tag", required=True)
    f.add_argument("--adapter-repo", default="Tonic/halo-ws-f-sft-v2")
    f.add_argument("--subfolder", default="")  # "" = base model
    f.add_argument("--n-blocks", type=int, default=24)
    f.add_argument("--seed", type=int, default=64122)
    w = sub.add_parser("wsft")
    w.add_argument("--data", default="Tonic/halo-kernel-traj-v2")
    w.add_argument("--file", default="sft.jsonl")
    w.add_argument("--out", default="Tonic/halo-kernel-w-sft-v2")
    w.add_argument("--tag", default="v2")
    a = ap.parse_args()
    if a.cmd == "fab":
        print(fab(a.tag, a.adapter_repo, a.subfolder, a.n_blocks, a.seed))
    else:
        print(wsft(a.data, a.file, a.out, a.tag))
