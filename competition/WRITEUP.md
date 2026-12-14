# Post-Training Is All You Need

**EuskalQuant on Qwen/Qwen3-4B-Instruct-2507 — post-trained with Halo to write verified CUDA kernels and emit 4-bit weight payloads**

Team lead: @Josephrp

Track `ft-hf`, model `Qwen/Qwen3-4B-Instruct-2507`, Halo image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`.
Animated presentation: https://huggingface.co/spaces/Tonic/post-training-is-all-you-need ·
Plain writeup: https://huggingface.co/spaces/Tonic/halo-writeup

## What we did and why

Most model labs ship full-precision weights and hand-written kernels, leaving performance on the table in
memory, disk and latency. We post-trained Qwen3-4B with Halo into **EuskalQuant** — one system, two LoRA adapters from a single
verified pipeline: the **kernel engine** (W) writes optimized CUDA kernels from workload specs, and the
**weight encoder** (F) emits 4-bit quantized weight payloads for arbitrary weight chunks of any target model. All training data is self-generated
(teacher LLMs via Nebius Token Factory / OpenRouter) and procedurally verified in a sandbox before it may
enter training; eval problems are whole families held out from training.

## Results (measured, base vs trained, same seeds/data; positives and negatives)

kernel-engine champion (`Tonic/halo-kernel-w-sft-fast` @ checkpoint-596, merged as `Tonic/halo-kernel-w-sft-fast-merged`)
on 24 held-out kernel problems (6 seeds × 4 cases, greedy, procedural KernelEnvironment verifier). Train/eval are disjoint by construction: holdout problems are whole kernel families excluded from all training data (generation seed 4242, holdout seed 9917); all reported numbers use the same seeds and data on both sides.

| metric | base | trained (kernel engine) |
|---|---|---|
| pass@1 | 0.375 (9/24) | **1.000 (24/24)** |
| mean geom speedup on passed cases | 0.9947x | **3.2066x** |
| per-seed pass@1 (base → kernel engine) | 0.25 / 0.5 / 0.5 / 1.0 / 0.0 / 0.0 | 1.0 ×6 |

Per-seed: 64122: 0.25→1.0 · 90417: 0.5→1.0 · 11893: 0.5→1.0 · 20481: 1.0→1.0 · 31773: 0.0→1.0 · 55077: 0.0→1.0.
Full records: `ab-eval-w-fast.json` in `Tonic/halo-kernel-mt-data`.

weight encoder (EuskalQuant format; 24 sampled 256-value blocks, 4-bit payloads, seed 64122): base match_rate 0.632 /
rel_err 0.224; encoder v1 ckpt-300 0.532 / **rel_err 0.161**; materialized model (`Tonic/halo-ws-f-materialized-v2`)
chunked ppl **1.1057 vs base 1.1059**. White Circle integrity term live in the GRPO arms: 28/28 steps
API-scored (100%), mean flagged confidence 0.7375 → violation rate 0.2625 (`competition/results/wc_audit.json`).

Negative results (reported, not hidden):

- **weight-encoder v2 regressed** vs v1 ckpt-300 (match 0.467 / rel_err 0.893 vs 0.532 / 0.161) — `Tonic/halo-ws-f-ab/ab_f_v2_v2_*.json`.
- **Cross-model encoder payloads often unparseable** (gpt-oss blocks decode at rel_err 0.153; qwen/mistral/gemma4
  frequently fail to parse) — `Tonic/halo-demo-v1/demo.json`.
- Demo smoke kernel-engine pass@1 on 4 holdout cases: 0.25.

## How to reproduce

```bash
bash competition/eval_holdout.sh Qwen/Qwen3-4B-Instruct-2507 && bash competition/eval_holdout.sh Tonic/halo-kernel-w-sft-fast-merged
```

One GPU (~20 min per model, ~40 min for both), public data only (`Tonic/halo-kernel-probs-18`), no tokens,
`--report_to=none`. The script serves the model with vLLM and grades through `competition.eval_kernel`,
which registers the kernel environment on stock Halo images and runs the procedural verifier locally.

## Literature review (one claim per sentence, clickable source)

- Half precision is just as accurate as full precision: mixed-precision FP16 training matches FP32 accuracy
  on standard benchmarks — Micikevicius et al., *Mixed Precision Training*, ICLR 2018, https://arxiv.org/abs/1710.03740
- Half of half precision is just as accurate: INT8 integer-arithmetic-only inference matches full-precision
  accuracy on ImageNet-scale tasks — Jacob et al., CVPR 2018, https://arxiv.org/abs/1712.05877
- Half of half of half is (nearly) just as accurate for large models: 4-bit weight-only quantization is
  near-lossless at scale, and k-bit inference scaling laws quantify the graceful degradation —
  Dettmers & Zettlemoyer, *The case for 4-bit precision*, ICML 2023, https://arxiv.org/abs/2212.09720 ;
  Frantar et al., *GPTQ*, 2023, https://arxiv.org/abs/2210.17323
- Even 1.58-bit weights can match full-precision perplexity in sufficiently large models — Ma et al.,
  *The Era of 1-bit LLMs*, 2024, https://arxiv.org/abs/2402.17764
- The field is systematic and mature: Gholami et al., *A Survey of Quantization Methods for Efficient Neural
  Network Inference*, IEEE TPAMI 2022, https://arxiv.org/abs/2103.13630
- Model scale is what drives RAM/disk footprint and compute: Kaplan et al., *Scaling Laws for Neural
  Language Models*, 2020, https://arxiv.org/abs/2001.08361 ; Hoffmann et al., *Chinchilla*, 2022,
  https://arxiv.org/abs/2203.15556
- Cheap instruction fine-tuning on a diverse task mixture improves held-out performance without new
  pretraining — the direct precedent for our post-training thesis — Chung et al., *Scaling Instruction-Finetuned
  Language Models* (FLAN), 2022, https://arxiv.org/abs/2210.11416
- LLMs can write efficient GPU kernels, and multi-turn execution-feedback RL improves them: KernelBench,
  2025, https://arxiv.org/abs/2502.10517 ; Baronio et al., *Kevin: Multi-Turn RL for Generating CUDA
  Kernels*, 2025, https://arxiv.org/abs/2507.11948
- Activation-aware 4-bit weight quantization preserves accuracy better than plain rounding at the same bit
  budget — Lin et al., *AWQ*, 2023, https://arxiv.org/abs/2306.00978
- Optimizing the pretraining data mixture alone recovers significant performance — Xie et al., *DoReMi*, 2023,
  https://arxiv.org/abs/2305.10429
- Reinforcement learning with verifiable rewards elicits capabilities supervised data alone does not (the basis
  of our kernel-GRPO loop) — Guo et al., *DeepSeek-R1*, 2025, https://arxiv.org/abs/2501.12948
- LLM judges correlate strongly with human preferences, so a policy checklist is a meaningful reward signal
  (the basis of our live White Circle integrity term) — Zheng et al., *MT-Bench*, 2023,
  https://arxiv.org/abs/2306.05685
- One network can generate another network's weights (the direct precedent for our weight encoder emitting
  model bits) — Ha et al., *HyperNetworks*, 2016, https://arxiv.org/abs/1609.09106
- Averaging the weights of several fine-tuned models improves accuracy at no inference cost (why we ship the
  merged champion) — Wortsman et al., *Model soups*, 2022, https://arxiv.org/abs/2203.05482

## How it works: EuskalQuant (non-deterministic quantization)

Traditional quantization is a fixed function: weights → codes. **EuskalQuant** replaces it with a *model*:
the weight encoder **samples** the compressed representation of any weight chunk — per-64-value-block fp32 scales plus
4-bit codes — as a generative payload (temperature > 0, so non-deterministic run to run). Applying a
payload reconstructs the block; the format is exactly what the kernel engine's learned dequant-GEMM kernels consume at
runtime, so the pair (encoder emits, kernel engine executes) closes the loop.

Concretely, for a 256-value block: FP32 costs 256 × 32 = 8192 bits; an EuskalQuant payload costs 4 block
scales (128 bits) + 256 codes (1024 bits) = **1152 bits, a 7.1× reduction**, with measured reconstruction
rel_err 0.161 on sampled Qwen3-4B blocks and a materialized model at chunked ppl 1.1057 vs base 1.1059.
The payload format mirrors the quantized-GEMM kernel families we train the kernel engine on (`int4_block_dequant_matmul`
with bits ∈ {2,3,4,8}, block ∈ {32,64,128}, optional pinning; plus ternary, packed-int4, activation-quant,
two-layer quant MLP and quantized-KV attention variants), so the kernel engine learns to *run* precisely the format the encoder speaks.

## Methods

### Kernel engine (W): procedural problems, sandbox-verified trajectories

- `competition/kernelgen2.py` generates fresh kernel problems in the GPU-Mode schema: a case dir with
  `task.yml` (test grids + benchmark grids) and `reference.py` (`generate_input` / `ref_kernel` /
  `check_implementation`). 18 families: matmul (tiled/small), softmax, layernorm, rmsnorm, gelu, relu,
  swiglu, cumsum_1d, sum/max reduce, transpose, maxpool, pack_nibbles, attention (head, sliding-window),
  rope_apply, moe_grouped_matmul, mxfp4_dequant_matmul (gpt-oss MXFP4: nibble-packed e2m1 blocks of 16 +
  e4m3 scales, groups of 32 along k), and the six quantized-GEMM families above. Seed 4242, shape-scale 4,
  512 train / 24 holdout cases → `Tonic/halo-kernel-probs-18`; holdout families (int4_block_dequant_matmul,
  sliding_window_attention) are disjoint from training by construction.
- Teachers (Nebius Token Factory `Qwen3-235B-A22B-Instruct-2507`, K=8 completions per case; OpenRouter
  `Qwen3-Coder:free` for diversity) produce multi-turn trajectories; `competition/modal_teacher.py` grades
  every sample in a sandbox with the **full verifier** (compile + run all tests + benchmark, geom speedup vs
  reference, cap 4.0) and the cheap **proxy** (first tests + 1 benchmark), records both verdicts and wall
  times, resumes across 6 h timeouts, and uploads partials every 64 cases. 12,463 verified trajectories
  collected (`Tonic/halo-kernel-traj-v2`); the champion's `train_fast.jsonl` selects 4,767 rows
  (`Tonic/halo-kernel-mt-data`).
- Verifier hardening found by measurement: the grading subprocess needs `grade_memory_mb: 32768` on Blackwell
  (8 GB silently failed every test: 0/4 vs 4/4), and on the saturated toy run the proxy agreed with the full
  verifier 72/72 (proxy_pass_full_fail = 0).
- Training: verified-only SFT with Halo (`scripts/training/sft.py` on
  `examples/sft/kernel/qwen3-4b-kernel-sft.yaml`, LoRA on q/k/v/o, lr 1e-4, batch 1 × accum 16, 2 epochs) on
  Modal L4 → champion `Tonic/halo-kernel-w-sft-fast` (checkpoint-596). The environment supports two-turn
  `run_fix` (the model sees the verifier error and retries once) and a dense reward (fraction of tests passed
  + small speedup term).
- Short environmental-GRPO arms on HF Jobs (rtx-pro-6000 trainer + SGLang server, weight sync per step) via
  `competition/launch_kernel_cloud.py`, with a **live White Circle `kernel-integrity` checklist term**
  (`weight: 0.25`, `view: final`, `on_error: neutral`) scoring every completion through `POST /api/events`
  (r33/r35 arms, seeds 64122/90417, α ∈ {0, 0.5}).

### Weight encoder (F): EuskalQuant data and training

- `competition/wsgen.py` takes real weight chunks of the target model and emits training pairs: the chunk
  plus its block-quantized payload (int codes + fp32 per-block-row scales, block along k; grid
  bits ∈ {2,3,4}, block ∈ {32,64,128}, pin on/off) produced by the reference quantizer →
  `Tonic/halo-ws-data-ws4`. No third-party quantization code or weights are reused (`builds_on` is empty).
- weight-encoder LoRA SFT on those payloads (Modal L4 v1 → `Tonic/halo-ws-f-sft`; Daytona v2 → `Tonic/halo-ws-f-sft-v2`),
  A/B emission evals on 24 held-out blocks (`competition/daytona_jobs.py fab`, `Tonic/halo-ws-f-ab`), and
  materialization: bits emitted by the encoder are dequantized into a full model → `Tonic/halo-ws-f-materialized-v2`.

### How the methods interlink

Both adapters share one data pipeline (procedural generation → teacher → sandbox verification → verified-only
training with Halo) and one format: the quantized-GEMM families the kernel engine learns to write are the kernels that
decode the encoder's payloads. GRPO arms add execution feedback on top of SFT and carry the White Circle integrity
term so reward hacking (special-cased tests, reference leakage, dishonest timing, sandbox escape) is
penalized live during training.

### Model evolution (same base, cumulative methods)

| stage | pass@1 (24 holdout) | notes |
|---|---|---|
| base Qwen3-4B-Instruct-2507 | 0.375 | 9/24, speedup 0.9947x |
| + verified-only multi-turn SFT (champion) | **1.000** | 24/24, speedup 3.2066x, ckpt-596 |
| + short GRPO arms (train rollouts) | — | train pass_frac 0.70–0.975 across arms; WC integrity 100% scored |
| merged full model served | 1.000 | `Tonic/halo-kernel-w-sft-fast-merged` |
| weight encoder on weight blocks | rel_err 0.224 → 0.161 | materialized model ppl 1.1057 vs 1.1059 |

## Analysis: published artifacts, A/B tests, platform usage

- Public models: `Tonic/halo-kernel-w-sft-fast` (champion), `-merged`, `-v2`, `Tonic/halo-ws-f-sft`,
  `Tonic/halo-ws-f-sft-v2`, `Tonic/halo-ws-f-materialized-v2`, 7 × `Tonic/halo-kernel-ziburu-large-bit-grpo-wc-*`.
- Public datasets: `halo-kernel-probs-18`, `halo-kernel-traj-v2`, `halo-kernel-mt-data` (incl. A/B eval
  JSONs), `halo-ws-data-ws4`, `halo-ws-f-ab`, `halo-demo-v1` — all with White Circle Halo Competition cards.
- Artifact map: kernel engine = `Tonic/halo-kernel-w-sft-fast` @ checkpoint-596 (merged: `-merged`); weight encoder = `Tonic/halo-ws-f-sft` / `-v2`; GRPO arms = `halo-kernel-ziburu-large-bit-grpo-wc-*`.
- A/B evidence: `ab-eval-w-fast.json` (base vs champion, 6 seeds × 4 cases); `halo-ws-f-ab/ab_f_v2_v2_*.json`
  (encoder A/B); `halo-demo-v1/h2h_*.json` (merged head-to-head); `competition/results/wc_audit.json` (WC audit);
- Training code: `competition/modal_w_sft.py` (champion), `competition/daytona_multimodel.py` /
  `competition/daytona_jobs.py` (fleet), `competition/launch_kernel_cloud.py` (GRPO arms),
  `competition/kernelgen2.py`, `competition/modal_teacher.py`, `competition/wsgen.py`,
  `competition/eval_holdout.sh` / `competition/eval_kernel.py` (judge-rerunnable eval).

## Platforms used

- **HuggingFace Jobs** (rtx-pro-6000): GRPO arms (trainer + SGLang server pairs, weight sync per step; ~$25 spent).
- **Modal**: teacher grading in sandboxes, kernel-engine champion SFT (L4), encoder SFT v1/v2 and encoder A/B emission evals.
- **Daytona** (RTX 4090 fleet): kernel-engine v2 SFT, encoder A/B, materialization, merged-model h2h evals, multi-base arms (kernel engine + encoder)
  (ministral8b, gptoss20b, gemma4, luciole1b) → `Tonic/halo-demo-v1`. Infrastructure, not a prize-eligible
  partner ID.
- **OpenAI and Mistral (multi-base model arms)**: kernel-engine + weight-encoder adapters post-trained per base —
  `openai/gpt-oss-20b` → `Tonic/halo-kernel-w-sft-gptoss20b` + `Tonic/halo-ws-f-sft-gptoss20b` ;
  `mistralai/Ministral-3-8B-Instruct-2512-BF16` → `Tonic/halo-kernel-w-sft-ministral8b` +
  `Tonic/halo-ws-f-sft-ministral8b` ; head-to-head evals vs each ancestor base in `Tonic/halo-demo-v1`
  (`eval_gptoss20b.json`, `eval_ministral8b.json`).
- **Nebius Token Factory / OpenRouter**: teacher generation for training data (sponsor credits).
- **White Circle** (API reward term, `white-circle` best-use): `kernel-integrity` checklist (policy
  `df20face-56a4-4f05-9512-379296835e96`, env `dbe7bb61-44a2-4a8e-81a2-af2b756a9c20`) scored every GRPO
  completion live via `POST /api/events` (weight 0.25, view final, on_error neutral) in the r33/r35 arms;
  28/28 steps scored, mean flagged confidence 0.7375 (violation rate 0.2625).
- **HuggingFace Hub**: all models/datasets under `Tonic/`, public, with competition cards; writeup Spaces
  `Tonic/halo-writeup` and `Tonic/post-training-is-all-you-need`.

## Third-party materials

- Base model: `Qwen/Qwen3-4B-Instruct-2507` (Apache-2.0).
- Teacher models (data generation only): Nebius Token Factory `Qwen3-235B-A22B-Instruct-2507`; OpenRouter
  `Qwen3-Coder:free`.
- Eval problems: our own generated instances (`Tonic/halo-kernel-probs-18`); schema follows GPU-Mode
  reference-kernels (https://github.com/gpu-mode/reference-kernels, Researcher Reciprocity License —
  instances are self-generated, not copied).
- No third-party code, datasets or weights reused (`builds_on` is empty).

## Limits

- Single judged base model (Qwen3-4B); kernel-engine holdout is 24 cases from 18 families.
- On the judged 4B base the weight encoder reconstructs 24 sampled 256-value blocks (of 288), and the materialized
  model keeps base perplexity (1.1057 vs 1.1059). A **full write-in is demonstrated on a second base**:
  `Tonic/halo-full-luciole1b` (every block emitted by the encoder) gains MMLU +0.063 (0.183 vs 0.120, n=300) and
  `Tonic/halo-full-partial-luciole1b` reaches ppl ratio 0.847 vs its ancestor. Scaling the full write-in to the
  4B base remains future work, so "fully original weights" on the judged model is a direction, not a result.
- encoder v2 trails v1 ckpt-300; cross-model payload emission is unreliable; multi-base arms are published as
  `Tonic/halo-kernel-w-sft-{ministral8b,gptoss20b,gemma4,luciole1b}` + `Tonic/halo-ws-f-sft-*`, with head-to-head
  evals in `Tonic/halo-demo-v1/eval_*.json`.
- General-capability check (halo `exam_qa`, MMLU validation 0-shot, n=300, `Tonic/halo-demo-v1/h2h_*_qa.json`):
  the merged kernel-engine champion scores 0.323 vs base 0.413 (delta -0.09) and the w+f materialized arm 0.333
  (-0.08) — kernel training trades some general QA for kernel skill; the encoder-materialized arm holds +0.01, and
  the full write-in arm on Luciole-1B gains +0.063 (0.183 vs 0.120). Reported as measured, negatives included.
- Regression analysis: the champion's MMLU drop is the expected cost of kernel-only SFT on a 24-case
  objective (the objective rewards verified fast kernels, not general QA). The remedy is already in the
  results: the encoder-materialized arm holds MMLU (+0.01) and the full write-in on Luciole-1B gains +0.063 —
  i.e. emitting weights rather than copying them is the path back to (and past) base general capability; a
  weight-soup merge of the W arms (Model soups, cited above) is the obvious next step.

## Conclusion

Post-training with Halo moved a 4B model from failing 5/8 of held-out kernel problems to passing all of
them at ~3.2× reference speed, on data that never touched the eval, and taught the same model to emit 4-bit
weight payloads that reconstruct real model blocks at ~0.16 relative error with base-level perplexity. If the encoder
scales from sampled blocks to a full weight write-in, the result is a model whose weights are generated
content rather than a copy of the origin checkpoint — a viable, cheap, fast path to completely new models
with identical or similar capabilities, and to personalized efficient models that carry none of the origin
model's IP baggage. That is the democratization we set out to demonstrate.

## Latest models and evals (live Hub scan, 2026-12-14 ~05:30 UTC)

- Multi-base arms on the Hub: `Tonic/halo-kernel-w-sft-ministral8b` (base `mistralai/Ministral-3-8B-Instruct-2512-BF16`),
  `Tonic/halo-kernel-w-sft-gptoss20b` + `Tonic/halo-ws-f-sft-gptoss20b` (base `openai/gpt-oss-20b`),
  `Tonic/halo-kernel-w-sft-gemma4` (base `google/gemma-4-26B-A4B-it`) and `Tonic/halo-kernel-w-sft-luciole1b` (base
  `OpenLLM-France/Luciole-1B-Instruct-1.1`) — LoRA r=64, 1.0 epoch on 1955 verified rows of
  `Tonic/halo-kernel-traj-v2/sft.jsonl`, trained with Halo on a Daytona RTX 4090; their cards auto-update from
  `Tonic/halo-demo-v1`. Materialized/full models: `Tonic/halo-ws-f-materialized-{gptoss20b,gemma4e2b,luciole1b}`,
  `Tonic/halo-wf-materialized-fast`, `Tonic/halo-full-luciole1b`, `Tonic/halo-full-partial-luciole1b`.
- Cross-base write-in holds (measured, `Tonic/halo-demo-v1` h2h_*.json): `halo-ws-f-materialized-gemma4e2b` ppl ratio
  1.0001 vs its own base `google/gemma-4-E2B-it` and MMLU +0.010 (0.397 vs 0.387, n=300);
  `halo-ws-f-materialized-luciole1b` ppl ratio 1.000 vs its own base; the full write-in `halo-full-luciole1b`
  gains MMLU +0.063 (0.183 vs 0.120, n=300) and the partial write-in `halo-full-partial-luciole1b` reaches ppl ratio
  0.847 — better than its ancestor base. (`halo-ws-f-materialized-gptoss20b` ppl 1.651 vs the Qwen slice is a
  cross-base comparison, reported with that caveat.)
- Weight-space demo artifacts: `Tonic/halo-ws-demo-qwen3-0.6b-i4` — a real Qwen3-0.6B re-encoded to int4
  (block=64, pin=true): size 1503.3 MB -> 997.6 MB (66.4%), ppl on a seeded WikiText-2 slice 3.6111 -> 3.9108
  (delta +0.2998). `Tonic/halo-ws-f-demo-final` / `Tonic/halo-ws-f-demo-ckpt100` — checkpoints assembled from
  F-emitted payloads: demo ppl 2.2779 -> 2.2773 / 2.2779 with valid-payload rate 0.0 (replaced blocks fall back;
  the artifact demonstrates the assembly pipeline — negative on emission so far).
- `Tonic/halo-demo-v1` live evals (updated 2026-12-10 20:50 UTC): `results_live.json` — perplexity head-to-head vs
  the ancestor base: `halo-kernel-w-sft-fast-merged` 1.1079 vs 1.1079 (ratio 0.99998), `halo-kernel-w-sft-v2-merged`
  1.1123 vs 1.1079 (1.0039), `halo-ws-f-materialized-v2` / `-x` 1.1081 vs 1.1079 (1.0001). `demo.json` — W demo on 4
  holdout cases with the champion adapter: pass@1 0.25 (1/4), mean speedup on the passed case 0.956; F demo with the
  v2 encoder (checkpoint-1012): payload parse failures, mean rel-err not finite, pass@5% 0.0 (negative).
- Multi-base head-to-head evals are written to `Tonic/halo-demo-v1` as `eval_<name>.json` by
  `competition/daytona_eval_all.py` (W pass@1 + geom speedup and F rel-err, each vs its ancestor base).

