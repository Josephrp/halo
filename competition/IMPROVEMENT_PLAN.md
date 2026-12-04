# Improvement plan: real GPU-Mode/Popcorn kernels + sponsor token providers

Goal: make the `ft-hf` kernel-RL experiment *meaningful* — i.e., an eval where the base
model does NOT saturate, so post-training shows a measurable gain — while staying
license-clean and earning partner best-use credit.

## 1. What we learned (from the 40-step run, see results/README.md)

- Procedural toy families (vec_add … sum_reduce, sizes ≤ 4096) saturate: base model already
  pass@1 = 1.00, 72/72 eval episodes pass. No headroom → no measurable improvement.
- VCV (α=0.5) showed no edge over plain GRPO at this difficulty; proxy verifier agreed
  with the full grid 72/72 and saved ~0.4s/episode (startup-dominated).
- Weights from a run are lost unless uploaded inside the job (`--upload-repo-prefix`,
  commit d42ddce1).

## 2. Real kernels instead of toys: GPU-Mode reference-kernels / Popcorn

`gpu-mode/reference-kernels` (the KernelBot/Popcorn problem set) uses exactly our case
schema: a problem folder with `task.yml` (tests + benchmarks grids) and `reference.py`
(`generate_input` / `ref_kernel` / `check_implementation`). `problems/glory/*` are
GPU-Mode-authored. Our `KernelEnvironment` grades that schema unmodified.

License (June 9 Researcher Reciprocity License): training on it is permitted because our
release is fully open (the license only restricts *closed* models). Obligations:
attribute GPU Mode, ship the LICENSE + Attachment A notice on the HF model/dataset cards,
list it in `builds_on`, and prefer GPU-Mode-authored problems (`glory`); check third-party
folders individually. Zero-friction fallback: `GPUMODE/KernelBook` `dataset_permissive`
or KernelBench (MIT).

Plan:
1. Vendor a *curated* subset of `problems/glory` (say 24 train / 6 holdout problems,
   whole problems held out — stronger than family-level split) into
   `competition/data/popcorn/` via a pinned commit + a fetch script, with the license
   file. Sizes bumped to the Popcorn grids (up to 2^24+ elements) so speedup is real.
2. Keep our procedural generator only as a smoke test.
3. Reward = Popcorn-style: pass all tests AND geom-mean speedup vs reference, capped —
   exactly what `KernelEnvironment` already computes.

## 3. Sponsor token providers (partner best-use tracks)

From the competition README, partner platforms: `modal`, `baseten`, `nebius` (Token
Factory), `openrouter`, `firecrawl`, `lovable`, `white-circle`. Token providers =
**Nebius Token Factory** and **OpenRouter** ($5M total credits pool).

Use them for:
1. **A strong teacher/judge model** for data generation and eval adjudication via
   OpenRouter/Nebius APIs — e.g., generate diverse prompts per kernel problem and use a
   frontier model's kernels as a "ceiling" reference in the writeup. Counts toward
   `openrouter` / `nebius` in `partner_tracks` + "Platforms used".
2. **Rollout inference at eval time**: run the *final eval* of base vs trained model
   through an OpenRouter-hosted copy of Qwen3-4B (or a Nebius endpoint) so the judged
   eval command needs no GPU and no local server — a one-command eval for the judges.
3. Optionally **Modal** for any CPU-side batch grading of submitted kernels during data
   prep (cheap, and counts toward `modal`).

Everything above must be disclosed in `partner_tracks` (section 6 of submission.yaml)
and the writeup's "Platforms used" with what ran and how much.

## 4. Experiment design (matched, 3 seeds)

- Model: Qwen/Qwen3-4B-Instruct-2507, LoRA GRPO on Halo, same recipes as now.
- Arms: α=0 (plain GRPO) vs α=0.5 (VCV) — keep, but now the proxy has a real chance to
  matter because Popcorn grids are big (full grid ~minutes; proxy ~seconds).
- 200 steps, 24 train problems, 6 held-out problems, gens=4, batch=4.
- Base-model eval per seed before training (already built: `--base-eval`).
- Upload every arm's LoRA to `MagellaX/halo-kernel-vcv-popcorn-s<seed>-a<alpha>`
  (`--upload-repo-prefix`), then merge the best arm into one public model repo for the
  submission.
- Eval command for judges: one command, no GPU, via OpenRouter/Nebius endpoint +
  `competition/eval_kernel.py`, scoring base vs trained on the held-out problems.

## 5. Success criteria

- Base model pass@1 on held-out Popcorn problems < 100% (else still saturated).
- Trained best arm beats base by a margin that exceeds 3-seed noise on mean
  speedup-capped reward; report every seed, no cherry-picking.
- Traces (`KERNEL_TRACE`) for every episode, incl. proxy-vs-full divergence counts.

## 6. Cost estimate

- Training runs: rtx-pro-6000 x2 at $2.75/hr; 200 steps ≈ 6 arms × ~80 min + evals ≈
  8–9 h → ~$48. Still the cheapest viable flavor (hopper image is sm_90-only).
- Sponsor credits cover the API-side teacher/eval calls; HF Jobs usage stays in HF
  credits. Total cash outlay stays well under ~$60.

## 7. Risks / mitigations

- Popcorn problems may be too hard for 4B → keep a mixed curriculum (some easy
  procedural + Popcorn) so reward is not all-zero early; watch `degenerate_group_frac`.
- License obligations → checklist in section 2; model card carries Attachment A notice.
- Token-provider eval must match judge reruns → pin model version + temperature 0 +
  same prompt template; record request IDs in traces.
