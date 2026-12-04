# Track 2 implementation plan (separate novelty track) — synthesize-then-train weight-space / quantization

Same track `ft-hf`, same base model `Qwen/Qwen3-4B-Instruct-2507`. Kept strictly separate
from Track 1: separate branch `ft-hf-weightspace`, separate run tag, separate submission
fields only if it wins `final_review`. Synthesis comes **before** any training: every
candidate weight-space edit is sandbox-verified first.

## 0. Idea

"Weight-space programming": instead of (only) generating text, the model is post-trained
to **predict weight-space edits** — quantization configs (bit-width, block size, pinning)
in the spirit of SamsungLabs/LittleBit (arXiv 2506.13771), or low-rank weight deltas —
such that applying the predicted edit to the base model keeps quality while cutting
memory/latency. Judge-facing eval is minutes-long and GPU-light: apply config, measure
perplexity + peak memory + latency vs base and vs a naive-quant baseline.

## 1. Pipeline

### Step 1 — License & provenance check (gate, RESOLVED Dec 4)
- `github.com/SamsungLabs/LittleBit` is licensed **CC BY-NC 4.0** (Attribution-
  NonCommercial; GitHub API reports NOASSERTION but the LICENSE file is CC BY-NC 4.0).
- **Decision: do NOT reuse LittleBit code or weights.** NC terms conflict with publishing
  a competition model publicly for a prize. We reimplement the *idea* (learned low-bit
  quantization configs, pin transitions) clean from the paper; `builds_on: []`, paper
  cited as inspiration in the writeup only. Recorded here and to be copied into
  SUBMISSION.md.

### Step 2 — Synthesize the verified dataset (provider + local GPU, ~$0 HF)
- New generator `competition/wsgen.py`: for each layer-block of Qwen3-4B, sample
  candidate configs {bits ∈ {2,3,4}, block ∈ {32,64,128}, pin ∈ {on,off}} (bounded
  grid, e.g. 200 configs).
- Apply each config to a *copy* of the model in a sandbox (or use a fast proxy: fake-
  quantize weights in memory), measure on a fixed 256-sample eval slice (WikiText-2 or
  C4 slice, public): perplexity delta vs base, simulated memory, est. latency.
- **Verified-only rule**: keep configs with perplexity delta ≤ threshold (e.g. ≤ +0.5)
  → `competition/data/ws/verified.jsonl` `{layer, config, ppl_delta, mem_gb, lat_ms,
  teacher_rationale}`. Failures kept separately for the verifier-calibration set.
- Teacher rationale: ask provider model to *explain* why a config passes/fails → this
  text becomes the SFT target ("weight-space programming" supervision).

### Step 3 — Train the predictor (HF Jobs)
- SFT: model learns prompt(config-space context) → config JSON, on verified.jsonl +
  rationales. Recipe `examples/sft/kernel/…`-style new `examples/sft/ws/qwen3-4b-ws-sft.yaml`.
- Optional short GRPO: reward = verifier-measured quality of the *predicted* config
  (sandbox-applied), 30 steps, 2 seeds, α=0 only (VCV is a Track-1 question).
- Launch via `launch_kernel_cloud.py`-pattern new `launch_ws_cloud.py` with
  `--run-tag ws`, upload to `Tonic/halo-ws-…`.

### Step 4 — Eval (judge-rerunnable, minutes, ~$0 GPU)
- `python -m competition.eval_ws.py --adapter <repo> --eval-slice <public slice>
  --baseline naive-4bit`: applies predicted config per layer, reports perplexity,
  peak memory, decode latency vs base and naive quant. Provider eval alternative via
  `eval_kernel_api`-style client if serving is needed.

### Step 5 — Submission fields (if selected)
- `builds_on`: LittleBit if reused, else none. Dataset + model public with cards;
  eval command = step 4 line; hardware `RTX 6000 PRO`; partner_tracks as used.

## 2. Budget & timeline
- Synthesis (step 2): local RTX 4050 too slow for 200 configs × 4B → use one HF
  rtx-pro-6000 job ~2 h (~$5.50) or Modal L4 batch (~$3).
- Training (step 3): SFT ~$5 + GRPO 2 seeds ~$10 → HF total for track 2 ≤ ~$20.
- Combined with Track 1 (~$28): HF ≤ $63 + $48 = ~$111 — **over the $100 cap**, so only
  one track may spend beyond ~$37 remaining; decide at the Dec 6 checkpoint which track
  gets the remaining budget (recommend Track 1; Track 2 runs only if Track 1 finishes
  early or uses providers more).

## 3. Risks
- Fresh environment in 6 days: mitigate by reusing Track 1's environment/verifier
  plumbing (sandbox, traces, launcher pattern).
- Quality guard threshold is arbitrary: calibrate on the verified set, report the
  threshold in the manifest honestly.
- Judge-rerun budget (30 min): eval must fit — fake-quantize in memory is seconds per
  config; keep the eval slice small (256 samples).
- License: gate in step 1 decides reuse vs clean reimplementation.

## 4. Tests (CPU)
- wsgen config grid bounds + verified-only filter.
- eval_ws determinism: same config → same ppl on fixed slice (seeded).
- card/submission schema for track 2.
