"""Cost-shared split GRPO: rollout server on a cheap Modal GPU, trainer on HuggingFace Jobs.

Halo's online GRPO only needs the rollout server's HTTP base URL (``vllm_server_base_url`` /
``sglang_server_base_url`` in the GRPO config — the weight-sync clients dial that URL for
``/pause_generation``, weight-update and ``/continue_generation``). So the rollout engine can live
on a spot L4 on Modal while the trainer runs on an HF Jobs GPU, and the two providers share the
cost instead of one provider billing both halves.

Layout:
  1. ``deploy_rollout`` — Modal app running SGLang (from the halo-grpo image) behind a public
     ``modal.web_server`` proxy; returns the public base URL.
  2. ``trainer_job_payload`` — builds the HF Jobs trainer payload with the rollout base URL
     injected, so no secrets cross providers beyond the public rollout endpoint.

CLI:
    python -m competition.grpo_split deploy-rollout --model Qwen/Qwen3-4B-Instruct-2507 --gpu L4
    python -m competition.grpo_split trainer-payload --config examples/grpo/online/...yaml \
        --rollout-url https://...modal.run --out trainer_job.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

ROLLOUT_IMAGE = "cr.hf.co/tonic/halo-grpo:v12"
ROLLOUT_PORT = 30000


def rollout_server_command(model: str, port: int = ROLLOUT_PORT) -> list[str]:
    """SGLang launch with the HTTP weight-sync routes the trainer dials (pause/update/resume)."""
    return [
        "/usr/bin/python3", "-m", "sglang.launch_server",
        "--model-path", model,
        "--host", "0.0.0.0",
        "--port", str(port),
        "--mem-fraction-static", "0.80",
    ]


def modal_rollout_app_source() -> str:
    """Source of the Modal app deployed by ``deploy-rollout``: SGLang subprocess + ASGI proxy."""
    return f'''import subprocess, modal
app = modal.App("halo-grpo-rollout")
image = modal.Image.from_registry({ROLLOUT_IMAGE!r})

@app.function(image=image, gpu="{{gpu}}", timeout=86400)
@modal.web_server(port={ROLLOUT_PORT})
def serve():
    import httpx, uvicorn
    from starlette.applications import Starlette
    from starlette.responses import Response
    proc = subprocess.Popen({rollout_server_command("{{model}}")!r})
    client = httpx.AsyncClient(base_url="http://127.0.0.1:{ROLLOUT_PORT}", timeout=300)
    app = Starlette()

    @app.route("/{{path:path}}", methods=["GET", "POST"])
    async def proxy(request):
        body = await request.body()
        r = await client.request(request.method, "/{{path:path}}".format(path=request.path_params["path"]),
                                 content=body, headers=dict(request.headers))
        return Response(r.content, status_code=r.status_code,
                        headers={{k: v for k, v in r.headers.items() if k.lower() not in ("transfer-encoding", "content-length")}})
    uvicorn.run(app, host="0.0.0.0", port={ROLLOUT_PORT})
'''


def deploy_rollout(model: str, gpu: str = "L4") -> str:
    """Deploy the rollout server to Modal and return its public base URL (blocking)."""
    src = modal_rollout_app_source().replace("{gpu}", gpu).replace("{model}", model)
    path = Path("/tmp/halo_rollout_app.py")
    path.write_text(src, encoding="utf-8")
    out = subprocess.run(
        ["modal", "deploy", str(path)], capture_output=True, text=True,
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "MODAL_IMAGE_BUILDER_VERSION": "2025.06"},
    )
    if out.returncode != 0:
        raise RuntimeError(f"modal deploy failed: {out.stderr[-2000:]}")
    for line in out.stdout.splitlines():
        if "https://" in line and "modal.run" in line:
            return line.strip().split()[-1].rstrip(".")
    raise RuntimeError(f"no modal.run URL in deploy output: {out.stdout[-2000:]}")


def trainer_job_payload(config_path: str, rollout_url: str, hardware: str = "H100",
                        name: str = "halo-grpo-split-trainer") -> dict[str, Any]:
    """HF Jobs trainer payload: the GRPO config with the remote rollout base URL injected.

    ``vllm_server_base_url`` wins over host:port in TRL's client precedence, and the SGLang path
    uses the same key in Halo's online config, so one injection covers both engines.
    """
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    cfg = dict(cfg)
    cfg["vllm_mode"] = "server"
    cfg["vllm_server_base_url"] = rollout_url
    cfg["report_to"] = "none"
    return {
        "name": name,
        "hardware": hardware,
        "command": ["bash", "-c",
                    f"torchrun --nproc_per_node=8 scripts/training/grpo/online.py {config_path} "
                    f"--vllm_server_base_url={rollout_url} --report_to=none"],
        "config": cfg,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("deploy-rollout")
    d.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    d.add_argument("--gpu", default="L4")
    t = sub.add_parser("trainer-payload")
    t.add_argument("--config", required=True)
    t.add_argument("--rollout-url", required=True)
    t.add_argument("--hardware", default="H100")
    t.add_argument("--out", default="trainer_job.json")
    args = ap.parse_args()
    if args.cmd == "deploy-rollout":
        print(deploy_rollout(args.model, args.gpu))
    else:
        payload = trainer_job_payload(args.config, args.rollout_url, args.hardware)
        Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
