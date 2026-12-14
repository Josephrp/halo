#!/usr/bin/env bash
# Judge-facing eval for the ft-hf submission: scores ONE served-able model on the
# held-out kernel problems. Usage: bash competition/eval_holdout.sh <model-repo-or-path>
# Downloads only public data (Tonic/halo-kernel-probs-18), needs no token, writes to /tmp.
set -euo pipefail
MODEL="${1:?usage: eval_holdout.sh <model-repo-or-path>}"
DATA=/tmp/halo-kernels18
python - "$DATA" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("Tonic/halo-kernel-probs-18", repo_type="dataset", local_dir=sys.argv[1])
PY
vllm serve "$MODEL" --port 8000 --dtype bfloat16 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 60); do
  curl -sf http://localhost:8000/v1/models >/dev/null 2>&1 && break
  sleep 5
done
python -m competition.eval_kernel \
  --env_type kernel \
  --dataset "$DATA/holdout.jsonl" --split holdout \
  --prompt_field prompt --context_fields case \
  --base_url http://localhost:8000/v1 --model "$MODEL" \
  --num_examples 24 --num_samples 1 --max_tokens 1024 --temperature 0.0 \
  --env_kwargs "{\"cases_root\": \"$DATA\", \"sandbox_backend\": \"local\", \"grade_memory_mb\": 32768}"
