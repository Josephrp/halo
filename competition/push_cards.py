"""Push HF-compliant competition model cards to the halo artifact repos that lack one.

Covers the W SFT adapters, the F SFT adapter and the F demo checkpoints. Cards carry
base model + license, competition purpose, data provenance, eval command and measured
results where they exist. Run from the repo root with HF_TOKEN set:

    python -m competition.push_cards
"""

from __future__ import annotations

import os
import subprocess

from huggingface_hub import HfApi

from competition.model_card import render_halo_model_card


def _commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def cards() -> dict[str, str]:
    commit = _commit()
    out = {}
    out["Tonic/halo-kernel-w-sft-fast"] = render_halo_model_card(
        title="halo-kernel-w-sft-fast (W model, champion arm)",
        description=(
            "LoRA SFT of Qwen3-4B-Instruct-2507 on 4,767 verified multi-turn kernel-writing "
            "trajectories (train_fast.jsonl, procedurally generated, LLM-verified). This is the "
            "champion W arm: pass@1 1.000 and 3.21x mean speedup on 24 held-out cases across 6 seeds "
            "vs base 0.375 pass@1 / 0.99x (see ab-eval-w-fast.json in Tonic/halo-kernel-mt-data)."
        ),
        track_tag="kernel-sft",
        usage=(
            "python -m competition.eval_kernel_api --adapter Tonic/halo-kernel-w-sft-fast "
            "--holdout 4 --seed 64122"
        ),
        results=(
            "| arm | pass@1 (24 held-out cases, 6 seeds) | mean speedup (passed) |\n"
            "|---|---|---|\n| base | 0.375 | 0.99x |\n| this adapter | 1.000 | 3.21x |"
        ),
        data_provenance=(
            "Tonic/halo-kernel-mt-data train_fast.jsonl — multi-turn kernel trajectories generated "
            "procedurally (competition/kernelgen2 + gen_multiturn.py) and verified by procedural "
            "compile/run checks; no third-party dataset."
        ),
        commit=commit,
        producer="modal_w_sft.py",
    )
    out["Tonic/halo-kernel-w-sft"] = render_halo_model_card(
        title="halo-kernel-w-sft (W model, full SFT)",
        description="LoRA SFT of Qwen3-4B-Instruct-2507 on the verified multi-turn kernel dataset (train.jsonl, 12,463 trajectories).",
        track_tag="kernel-sft",
        commit=commit,
        producer="modal_w_sft.py",
    )
    out["Tonic/halo-kernel-sft-r1"] = render_halo_model_card(
        title="halo-kernel-sft-r1 (early SFT pilot adapter)",
        description="Early LoRA SFT pilot adapter on procedurally generated kernel tasks; kept for provenance of the pilot arm (holdout pass@1 0.833 vs base 0.500 on the pilot split).",
        track_tag="kernel-sft",
        commit=commit,
        producer="modal_sft.py",
    )
    out["Tonic/halo-ws-f-sft"] = render_halo_model_card(
        title="halo-ws-f-sft (F model: binary payload emitter)",
        description=(
            "LoRA SFT of Qwen3-4B-Instruct-2507 that emits quantized weight payloads (int4 codes per "
            "64-value block) for held-out blocks of a real checkpoint. A/B on 24 held-out blocks of "
            "the 4B (seed 9917): checkpoint-100 and checkpoint-300 both score valid-payload rate 0.0 "
            "(ab_f_ckpt100.json / ab_f_final.json in Tonic/halo-ws-f-ab) — the emitter does not yet "
            "produce decodable payloads; kept as the training artifact behind the demo pipeline."
        ),
        track_tag="weightspace",
        dataset="Tonic/halo-ws-data-ws3",
        usage="modal run competition/modal_f_ab.py::f_ab --tag final --adapter-subfolder checkpoint-300",
        results=(
            "| arm | valid-payload rate | rel err | demo ppl (orig -> demo) |\n|---|---|---|---|\n"
            "| base | 0.0 | 0.0 | 2.2779 -> 2.2779 (ckpt100) |\n"
            "| adapter checkpoint-300 | 0.0 | 0.043 | 2.2779 -> 2.2773 |"
        ),
        data_provenance=(
            "Payload trajectories quantized from real model blocks with the deterministic reference "
            "scheme (wsgen.py); calibration in Tonic/halo-ws-data-ws3."
        ),
        commit=commit,
        producer="modal_f_sft.py",
    )
    for tag, ppl_demo, rel in (("final", "2.2773", "0.043"), ("ckpt100", "2.2779", "0.0")):
        out[f"Tonic/halo-ws-f-demo-{tag}"] = render_halo_model_card(
            title=f"halo-ws-f-demo-{tag} (demo checkpoint assembled from F-emitted payloads)",
            description=(
                f"Checkpoint of Qwen3-4B-Instruct-2507 assembled by replacing held-out blocks with "
                f"payloads emitted by the F adapter ({tag}). Demo ppl on a seeded WikiText-2 slice: "
                f"2.2779 -> {ppl_demo}; adapter valid-payload rate 0.0 (rel err {rel}), so replaced "
                f"blocks fall back and ppl is unchanged — the artifact demonstrates the assembly "
                f"pipeline, not yet a smaller usable model."
            ),
            track_tag="weightspace",
            library_name="transformers",
            dataset="Tonic/halo-ws-data-ws3",
            usage=f"AutoModelForCausalLM.from_pretrained('Tonic/halo-ws-f-demo-{tag}')",
            artifact="full model checkpoint",
            commit=commit,
            producer="modal_f_ab.py",
        )
    return out


def main() -> None:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    for repo_id, card in cards().items():
        assert "{" not in card, f"unrendered field in card for {repo_id}"
        api.upload_file(
            path_or_fileobj=card.encode(),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"docs: compliant White Circle Halo Competition model card for {repo_id}",
        )
        print("pushed card:", repo_id)


if __name__ == "__main__":
    main()
