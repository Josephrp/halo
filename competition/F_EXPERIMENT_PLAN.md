# Track 2 (F model) — diagnosis confirmation + experiment plan

## What the A/B actually showed (measured, not inferred)

Artifacts: `Tonic/halo-ws-f-ab` (`ab_f_{final,ckpt100}.json`, `ab_f_*_emitted.jsonl`).
Diagnostic: `competition/f_diag.py` (emitted payload vs `wsgen.quantize_block_codes`).

Adapter (checkpoint-300), 24 held-out 4B blocks (seed 9917, bits=4, block=64, pin=True):

- **Format is learned**: all adapter rows parse as `{"config", "blocks":[{"scale","q"}]}`
  with in-range int4 codes. (Base arm emits `<think>`+prose and never parses — expected.)
- **Codes are wrong**: q exact-match vs reference = **69%** (3885/5632); scales exact = **0/88**
  (emit/ref scale ratio 0.64–1.59, mean 0.94). 2/24 rows have wrong length (255/289 vs 256)
  — truncation/over-generation at `max_new_tokens=4096`.
- **Errors are diffuse**: mismatches spread over all q values and all block positions —
  general code-prediction noise, not a pin-bin or block-edge artifact.
- rel err vs real chunk: mean 0.121. Even with a perfect procedural scale correction,
  0/22 blocks reach 5% — the codes themselves must improve.
- **Metric bug**: `ws_ab.valid_payload` demands rel ≤ 1e-3 vs the *real* chunk, which int4 can
  never satisfy (inherent error ~4–12%). The registered verifier `payload_decode` correctly
  compares vs the *fake-quantized* reference. Fix the A/B scorer to use the fake-quant
  reference (or report exact-match rate); keep the 1e-3 tol there — that one is achievable
  only with exact codes.

Conclusion: the demo pipeline works; the emitter's fidelity is the gap. The claim "a smaller
model made by our model" needs exact (or corrector-closed) codes, not just valid JSON.

## Experiment plan

### Phase 0 — confirm the diagnosis cheaply (no training; ~1 L4-hour)
1. Re-score both tags with `f_diag.py` (fake-quant reference, 1e-3) → graded baseline.
2. Ablations on the existing checkpoint-300, 24 blocks each:
   a. prompt with the scale included (amax/(levels-1) computable from the values) — model only
      predicts 256 codes;
   b. grammar/JSON-constrained decoding (guarantees parse + exact length; fixes the 255/289 rows);
   c. max_new_tokens 8192 (rule out truncation);
   d. temperature 0 vs 0.3 (greedy already used; confirm).
3. Corrector ceiling: `payload_correct` = clip q to range + recompute per-block scale +
   re-round codes — measures the best a procedural post-processor can do alone.

### Phase 1 — data work (procedural, license-clean; CPU + one L4 for block freezing)
- Generate 20k–50k blocks from real weights of several models (Qwen3-4B, Qwen3-0.6B/1.8B,
  openai/gpt-oss-20b: dense 2-D matrices plus MXFP4-dequantized MoE experts via
  ws_ab.freeze_blocks(include_mxfp4=True), streaming so only selected tensors load), all layer
  types, seeds disjoint from holdout 9917. Relaunches accumulate into the same ws4 splits (dedup
  by model/block/config), so new families append without regenerating.
- Configs per block: (bits, block, pin) ∈ {(4,64,True), (4,64,False), (8,64,True), (4,128,True),
  (4,32,True), (8,32,True)} — block=32 rows match the MXFP4 group size of gpt-oss experts.
- Labels: reference payload from `wsgen.quantize_block_codes`, kept only if it passes
  `payload_decode` vs fake-quant reference (rel ≤ 1e-3) — same filter as `modal_f_sft.build_rows`.
- Prompt variants in the mix: with-scale, without-scale, two-turn (scale → codes), so the
  model learns each interface.
- Publish as `Tonic/halo-ws-data-ws4` (dataset card, provenance, license).

### Phase 2 — verifiers / correctors (pure functions, adversarial-tested in tests/cpu)
- `payload_decode` (exists) — validity vs fake-quant reference.
- `payload_correct` (new) — procedural corrector: range-clip, optimal per-block scale,
  optional re-round; returns corrected payload + achieved rel err. Used both as a scorer and
  as the demo's decoder.
- `payload_match_rate` — exact-code match fraction (the GRPO reward signal).
- Register all in `competition/verifiers` + halo environment, with adversarial tests
  (wrong length, out-of-range q, wrong scale, swapped blocks).

### Phase 3 — training (Modal L4 / HF Jobs; cheapest first)
1. SFT v2 on ws4 with LoRA rank 64 (vs 16), 2–3 epochs, max_length 8192 — the current 300-step
   run was likely undertrained on a small dataset (ws2/ws3 verified.jsonl are empty; only
   calibration rows existed).
2. GRPO wave on F with reward = `payload_match_rate` (+ corrected rel err shaping), using the
   same HF-Jobs two-job layout as W's r35 run; 2 seeds × 30 steps; optional White Circle
   integrity term for the writeup's violation table.
3. Curriculum: start at bits=8 (easy exact match), then bits=4.

### Phase 4 — hybrid demo + success criteria
- Assemble a checkpoint from **corrected** adapter payloads (emitted blocks int8-coded int4,
  rest bf16), load, ppl on the same seeded WikiText-2 slice.
- Compare at equal bytes vs the deterministic int4 baseline: valid-payload rate (fake-ref,
  1e-3), rel err, bytes, demo ppl vs original (guard: within +0.5 ppl of original at 4-bit).
- Success = valid-payload rate > 0 on held-out blocks AND demo ppl within guard AND smaller
  artifact; stretch = beating the deterministic baseline's size/quality tradeoff.

## Cost estimate
- Phase 0: ~1 L4-hour (~$1). Phase 1: CPU generation + one L4 for freezing (~2–3 h, ~$3).
  Phase 3 SFT: ~2–4 L4-hours (~$4); GRPO: 2 × (server+trainer) rtx-pro-6000 ~1 h (~$40-60 on HF Jobs).
  Total well under the remaining budget; run phases sequentially, gate Phase 3 on Phase 0/1.

### Phase 3 (launched 2026-12-08) — SFT v2 on ws4
- competition/modal_f_sft_v2.py: trains Qwen3-4B LoRA rank 64 (all attn+MLP proj), max_length 4096,
  2 epochs, on Tonic/halo-ws-data-ws4 train.jsonl (36k verified rows) -> Tonic/halo-ws-f-sft-v2,
  checkpoints uploaded every 100 steps, trackio to Tonic/halo-trackio.
- Size/speed accounting: the F A/B harness (ws_ab.py) already reports total_bytes (int8 codes +
  fp32 scales + metadata) and ppl per emitter; W-side speedup is geom_speedup per trajectory
  (calibration.json + ab-eval). Both feed the manifest result tables.
