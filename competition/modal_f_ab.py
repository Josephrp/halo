"""Track 2 F A/B + combined demo on one Modal L4.

1. Freezes held-out blocks from a real model (default Qwen/Qwen3-4B-Instruct-2507 (the F adapter's base; the 0.6B crashed adapter loading), holdout seed 9917 —
   disjoint from the training seed 4242).
2. For each arm (base, adapter): generates a quantized payload per block greedily, then
   scores with the procedural payload_decode semantics: valid-payload rate, rel err, bytes.
3. Assembles a demo checkpoint from the adapter's payloads (emitted blocks int8-coded int4,
   rest bf16), loads it, and scores ppl on a seeded WikiText-2 slice vs the original model.
4. Writes ab_f_<tag>.json + demo report to datasets/Tonic/halo-ws-f-ab, and the assembled
   demo checkpoint to models/Tonic/halo-ws-f-demo-<tag>.

Run from halo-private root:
  set -a; . ../scratchpad-ref/modal.env; set +a; export MODAL_IMAGE_BUILDER_VERSION=2025.06 PYTHONIOENCODING=utf-8
  modal run competition/modal_f_ab.py::f_ab --tag v1
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import modal
from huggingface_hub import HfApi, upload_file, upload_folder

MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # the F adapter was trained on the 4B; loading it onto the 0.6B crashes with LoRA shape mismatch
HOLDOUT_SEED = 9917  # disjoint from F training seed 4242
OUT_DATASET = "Tonic/halo-ws-f-ab"
OUT_MODEL = "Tonic/halo-ws-f-demo"
BITS, BLOCK, PIN = 4, 64, True

app = modal.App("halo-ws-f-ab")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


@app.function(
    gpu="L4",
    image=image,
    secrets=[modal.Secret.from_name("halo-hf")],
    timeout=14400,
)
def f_ab(
    adapter_repo: str = "Tonic/halo-ws-f-sft",
    adapter_subfolder: str = "",  # latest checkpoint-N
    n_blocks: int = 24,
    bits: int = BITS,
    arms: str = "base,adapter",
    tag: str = "v1",
) -> dict:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace")
    from competition import wsgen
    from competition.ws_ab import emit_prompt, freeze_blocks, parse_payload, payload_rel_err, summarize

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # --- held-out blocks ---
    blocks = freeze_blocks(MODEL, n_blocks, HOLDOUT_SEED)
    logging.info("froze %d held-out blocks (seed %d)", len(blocks), HOLDOUT_SEED)

    # --- resolve adapter subfolder (latest checkpoint-N) ---
    api = HfApi()
    if adapter_repo and not adapter_subfolder:
        cps = sorted(
            (f.path.split("/")[0] for f in api.list_repo_tree(adapter_repo, repo_type="model")
             if f.path.startswith("checkpoint-")),
            key=lambda n: int(n.split("-")[1]),
        )
        adapter_subfolder = cps[-1] if cps else ""
        logging.info("adapter subfolder: %s", adapter_subfolder)

    tok = AutoTokenizer.from_pretrained(MODEL)
    results = {}

    # resume: skip (arm, block) pairs already emitted in a previous attempt
    done: set[tuple[str, str]] = set()
    try:
        from huggingface_hub import hf_hub_download
        prev = hf_hub_download(OUT_DATASET, f"ab_f_{tag}_emitted.jsonl", repo_type="dataset")
        for line in Path(prev).read_text(encoding="utf-8").splitlines():
            if line.strip():
                e = json.loads(line)
                done.add((e.get("arm", ""), e.get("block_id", "")))
                results.setdefault(e.get("arm", ""), {"summary": None, "emitted": []})
                results[e["arm"]]["emitted"].append(e)
        logging.info("resuming with %d already-emitted blocks", len(done))
    except Exception:
        pass

    for arm in arms.split(","):
        adapter = adapter_repo if arm == "adapter" else None
        model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")
        if adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter, subfolder=adapter_subfolder or None)
        model.eval()

        emitted = results.get(arm, {}).get("emitted", [])
        for b in blocks:
            if (arm, b["block_id"]) in done:
                continue
            prompt = emit_prompt(b["chunk"], bits, BLOCK, PIN)
            msgs = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=4096, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            try:
                payload = parse_payload(gen)
            except Exception as e:
                payload = {"error": str(e), "raw": gen[:2000]}
            emitted.append({"block_id": b["block_id"], "seed": b["seed"], "chunk": b["chunk"],
                            "payload": payload, "arm": arm})
            logging.info("[%s] %d/%d %s", arm, len(emitted), len(blocks), b["block_id"])
        results[arm] = {"summary": summarize(emitted, bits), "emitted": emitted}
        # incremental flush so a client death loses at most one block
        lines = "".join(json.dumps(e, sort_keys=True) + "\n" for a in results for e in results[a]["emitted"])
        upload_file(path_or_fileobj=lines.encode(), path_in_repo=f"ab_f_{tag}_emitted.jsonl",
                    repo_id=OUT_DATASET, repo_type="dataset", commit_message=f"partial {tag}")
        del model
        torch.cuda.empty_cache()

    # --- demo: assemble a checkpoint from the adapter's emitted payloads ---
    demo = {"assembled": False}
    if "adapter" in results:
        from safetensors.torch import load_file, save_file
        from huggingface_hub import snapshot_download

        snap = snapshot_download(MODEL)
        out_dir = Path(f"/tmp/demo-ckpt-{tag}")
        out_dir.mkdir(exist_ok=True)
        import shutil
        replaced = 0
        for f in Path(snap).glob("*.safetensors"):
            tensors = load_file(str(f))
            for e in results["adapter"]["emitted"]:
                name, off = e["block_id"].rsplit("#", 1)
                if name in tensors and tensors[name].dim() == 2:
                    off = int(off)
                    payload = e["payload"]
                    if "blocks" not in payload:
                        continue
                    q_all = [q for bl in payload["blocks"] for q in bl.get("q", [])]
                    if len(q_all) != len(e["chunk"]):
                        continue
                    flat = tensors[name].reshape(-1)
                    # dequantize emitted payload into the weight slice
                    scale_iter = [bl["scale"] for bl in payload["blocks"]]
                    qi = 0
                    for bl_i, bl in enumerate(payload["blocks"]):
                        for q in bl.get("q", []):
                            if off + qi < flat.shape[0]:
                                flat[off + qi] = q * scale_iter[bl_i]
                            qi += 1
                    replaced += 1
            save_file(tensors, str(out_dir / f.name), metadata={"format": "pt"})
        demo["blocks_replaced"] = replaced
        for f in Path(snap).glob("*.json"):
            shutil.copy(f, out_dir / f.name)
        shutil.copy(Path(snap) / "tokenizer.json", out_dir / "tokenizer.json") if (Path(snap) / "tokenizer.json").exists() else None
        demo["assembled"] = True
        demo["out_dir"] = str(out_dir)

        # ppl on a seeded WikiText-2 slice, original vs assembled demo checkpoint
        def ppl(model_dir):
            from datasets import load_dataset
            ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")  # bare "wikitext" 307-redirects and hf:// URI parsing rejects the namespace-less id
            text = "\n".join(ds[i]["text"] for i in range(200))
            m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="auto")
            t = AutoTokenizer.from_pretrained(model_dir)
            ids = t(text, return_tensors="pt").input_ids[0]
            # chunked: one forward over the whole slice OOMs (logits are seq_len x vocab on a 22 GiB L4)
            total, ntok = 0.0, 0
            with torch.no_grad():
                for i in range(0, max(len(ids) - 1, 1), 2048):
                    chunk = ids[i : i + 2049].unsqueeze(0).to(m.device)
                    loss = m(input_ids=chunk, labels=chunk).loss  # loss is None without labels
                    total += float(loss) * (chunk.shape[1] - 1)
                    ntok += chunk.shape[1] - 1
                    del chunk, loss
            del m
            torch.cuda.empty_cache()
            return total / max(ntok, 1)

        demo["ppl_original"] = ppl(snap)
        demo["ppl_demo"] = ppl(str(out_dir))
        api.create_repo(repo_id=f"{OUT_MODEL}-{tag}", repo_type="model", exist_ok=True, private=False)
        upload_folder(folder_path=str(out_dir), repo_id=f"{OUT_MODEL}-{tag}", repo_type="model",
                      commit_message=f"demo checkpoint assembled from F-emitted payloads (tag {tag})")
        logging.info("demo ppl: original %.3f -> demo %.3f", demo["ppl_original"], demo["ppl_demo"])

    report = {
        "tag": tag, "model": MODEL, "holdout_seed": HOLDOUT_SEED, "n_blocks": n_blocks,
        "bits": bits, "block": BLOCK, "pin": PIN,
        "adapter_repo": adapter_repo, "adapter_subfolder": adapter_subfolder,
        "arms": {a: {"summary": results[a]["summary"]} for a in results},
        "demo": {k: v for k, v in demo.items() if k != "emitted"},
    }
    api.create_repo(repo_id=OUT_DATASET, repo_type="dataset", exist_ok=True, private=False)
    upload_file(path_or_fileobj=json.dumps(report, indent=2).encode(),
                path_in_repo=f"ab_f_{tag}.json", repo_id=OUT_DATASET, repo_type="dataset",
                commit_message=f"F A/B + demo {tag}")
    # also store raw emitted payloads for inspection (one JSON per line)
    lines = "".join(json.dumps(e, sort_keys=True) + "\n" for a in results for e in results[a]["emitted"])
    upload_file(path_or_fileobj=lines.encode(),
                path_in_repo=f"ab_f_{tag}_emitted.jsonl", repo_id=OUT_DATASET, repo_type="dataset",
                commit_message=f"F A/B emitted payloads {tag}")
    logging.info("SUMMARY %s", json.dumps(report["arms"], indent=2))
    return report["arms"]
