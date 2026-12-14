# White Circle reward term for kernel GRPO

Setup runbook (do once per team):

1. Create a White Circle account and a dedicated environment `halo-kernel-rl` (us).
2. `export WHITECIRCLE_API_KEY=wc-...`
3. `create-whitecircle-policies --dry-run` then for real, applying `policies.json`.
4. Copy `term.example.json` to `term.json`, fill in `environment_id`. **Never commit `term.json`**
   (it is gitignored; the key never lives in a file we commit).
5. Smoke first:
   `python -m competition.launch_kernel_cloud --smoke --wc --wc-environment-id <id>`
   Gate on the launch probe passing and `whitecircle/integrity/scored == 1.0`.
6. Production runs use `on_error: neutral` (a White Circle outage must not kill a paid run);
   `on_error: invalid` is only for the smoke run to prove the probe fails loud.

Rules: exactly one WC term on the dedicated environment (never the cookbook's shared one);
one POST per completion per term; White Circle stays out of `run.command`/`eval_command`
(judges rerun token-free) — it lives in the training reward and artifacts only.
