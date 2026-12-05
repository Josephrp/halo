# Providers, credits, and cost reduction — investigation + plan

## What the competition actually offers (verified against whitecircle.com/halo/competition + Terms, Nov 26 2026)

- **$5M in compute and API credits** shared across accepted teams, "while supplies last";
  partner credits are subject to each partner's terms and usable **solely for competition
  work** (Terms §3). No resale, no extra accounts.
- Partners: OpenAI, Google DeepMind, Mistral, Thinking Machines, NVIDIA, Hugging Face,
  **Modal, Baseten, Nebius Token Factory, Firecrawl, OpenRouter, AWS, Lovable**.
- **Best-use tracks** (manifest `partner_tracks` + writeup "Platforms used"):
  `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle`.
  A platform you don't disclose can't count toward its prize.
- Provider notes gathered: Nebius Token Factory runs a free API tier
  (`https://api.tokenfactory.nebius.com/v1`, ~11 free models, no card); OpenRouter is a
  router billing provider rates + fee, with ~12 free model variants in its catalog;
  Modal gives new users ~$30/month GPU credit, billed per second, scales to zero.
- Fair-play constraints that shape cost tactics (Terms §5): no caching benchmark outputs,
  no detecting test shapes, no using hidden eval data. So "cheap" must come from
  infrastructure choices, not from gaming the eval.

## Where our HF-credit spend actually went

~$25 of HF Jobs spend so far, of which only ~$17 was real experiment (smoke + 10-step +
40-step runs); the rest was failed launches (wrong arch image, unbound shell var, eval
registry, 8GB verifier cap) — each billed while debugging. Lessons baked in: render +
`bash -n` the bootstrap locally, match image arch to GPU (hopper=sm_90 only → blackwell
image on rtx-pro-6000), cancel orphan servers immediately, queue time is free.

## How to cut HF credit usage further

1. **Move non-training workloads off HF Jobs entirely:**
   - Judge-facing eval and teacher/judge calls → **OpenRouter / Nebius Token Factory**
     API (per-token, no GPU idle). Eval becomes a one-command, no-GPU script.
   - Data generation (fresh kernel variants, prompt diversity, bug injection for the
     diagnosis task) → same APIs, batched.
   - Batch grading of generated kernels during data prep → **Modal** (per-second billing,
     scales to zero; custom image so our code ships).
2. **Keep only the trainer+rollout server on HF Jobs**, and only while actually training:
   share one server across all seeds/arms (already), cancel it the moment the trainer
   finishes (do it in the bootstrap, not manually), prefer the cheapest flavor that runs
   the image (rtx-pro-6000 at $2.75/hr is the floor given sm_90-only hopper image).
3. **Shrink pilot cost:** 0.6B smoke first (done), 10-step pilots before 200-step runs,
   fewer seeds for exploration (1 seed) and full 3 seeds only for the final matched run.
4. **Distribute across providers' free tiers:** run parallel pilots on Modal credits and
   HF credits simultaneously instead of sequentially on one budget; use Nebius/OpenRouter
   free model variants for any non-critical inference (prompt engineering, log analysis).
5. **Avoid waste by construction:** pre-flight checks (bootstrap syntax, arch match,
   memory cap, registry) before every launch; never leave a server running after the
   trainer exits (add auto-cancel to the bootstrap).

## Additional improvements (beyond cost)

1. Harder, contamination-free eval: fresh procedural instances derived from real
   Popcorn/glory specs at large sizes; whole-problem holdout (see IMPROVEMENT_PLAN.md).
2. Keep VCV but measure it properly at scale (gens=4, 200 steps) — at 40 steps it was noise.
3. Add the kernel-diagnosis task (bug + real fault log → fix) as a second eval; synthetic
   bugs make it memorization-resistant by construction.
4. Upload every arm's LoRA from inside the job (`--upload-repo-prefix`); merge best arm
   into one public model with license notices (Attachment A if reference-kernels used).
5. Record provider request IDs in KERNEL_TRACE so the partner-track usage report is
   auditable ("what ran there and how much").
