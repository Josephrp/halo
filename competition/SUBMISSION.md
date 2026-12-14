# Submission

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Best-use tracks: modal, nebius, openrouter, white-circle (Daytona was also used as GPU infrastructure; it is not a prize-eligible partner ID, see the writeup's "Platforms used"). OpenAI and Mistral are covered as multi-base model arms (repos below), not as prize-eligible partner IDs
- Team lead: @Josephrp
- Branch of the public fork that holds the final code: submission
- Writeup: https://huggingface.co/spaces/Tonic/halo-writeup (also in `competition/WRITEUP.md`); animated presentation: https://huggingface.co/spaces/Tonic/post-training-is-all-you-need ("Post-Training Is All You Need")

## What changed and why

Post-trained with Halo (image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) into **EuskalQuant**, one
system with two LoRA adapters: the **kernel engine** (`Tonic/halo-kernel-w-sft-fast`, champion) writes verified
CUDA kernels from workload specs; the **weight encoder** (`Tonic/halo-ws-f-sft` ckpt-300, v2
`Tonic/halo-ws-f-sft-v2`) emits 4-bit weight-block payloads for any target model's chunks, and a full model
rebuilt from the encoder's emitted bits was published (`Tonic/halo-ws-f-materialized-v2`). All training data is self-generated (teacher LLMs via Nebius/OpenRouter)
and procedurally verified; eval families are held out from training. Training ran on HF Jobs (rtx-pro-6000),
Modal, and a Daytona RTX 4090 fleet (`competition/daytona_fleet.py`); multi-base arms (kernel engine + encoder) per base are published: OpenAI `openai/gpt-oss-20b` →
`Tonic/halo-kernel-w-sft-gptoss20b` + `Tonic/halo-ws-f-sft-gptoss20b`; Mistral
`mistralai/Ministral-3-8B-Instruct-2512-BF16` → `Tonic/halo-kernel-w-sft-ministral8b` +
`Tonic/halo-ws-f-sft-ministral8b`; plus gemma4 / luciole1b arms and demo + head-to-head eval artifacts under
`Tonic/halo-demo-v1` (`demo.json`, `eval_*.json`, `h2h_*.json`).

## Result

pass@1 on 24 held-out kernel problems (6 seeds x 4 cases, procedural KernelEnvironment verifier, greedy):
**base 0.375 -> kernel engine 1.000**; mean geometric speedup on passed cases **0.9947x -> 3.2066x** (per-seed points in
`submission.yaml`). weight-encoder arm (24 blocks, 4-bit): base match 0.632 / rel-err 0.224; v1 ckpt-300 0.532 / 0.161;
v2 final 0.467 / 0.893 (`Tonic/halo-ws-f-ab/ab_f_v2_v2_*.json`); materialized model ppl 1.1057 vs base 1.1059.

## How to reproduce

```bash
bash competition/eval_holdout.sh Qwen/Qwen3-4B-Instruct-2507 && bash competition/eval_holdout.sh Tonic/halo-kernel-w-sft-fast-merged
```

1 GPU (measured training on RTX 6000 PRO; eval grading procedural), ~20 min per model (~40 min for both), public data only, no tokens. The trained side is the full merged champion; the LoRA itself is `Tonic/halo-kernel-w-sft-fast` @ checkpoint-596.

## What it builds on

Nothing external: self-generated verified data; base model Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0).

## Limits

Single judged base model; kernel-engine holdout 24 cases / 18 families; the encoder reconstructs sampled blocks, not a full
independent checkpoint; encoder v2 trails v1 ckpt-300; multi-base arms were still landing at push time.

## Acknowledgment

- Rules read and accepted by: @MagellaX, 2026-12-02
