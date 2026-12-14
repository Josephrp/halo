"""Quick probe: freeze a few blocks from openai/gpt-oss-20b (validates the mxfp4 path)."""

from __future__ import annotations

import modal

app = modal.App("halo-ws-f-probe")
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_TOKEN": __import__("os").environ.get("HF_TOKEN", "")})
    .add_local_dir("competition", "/workspace/competition")
    .add_local_dir("halo", "/workspace/halo")
)


@app.function(gpu="L4", image=image, timeout=3600)
def probe(n: int = 8, seed: int = 4242) -> dict:
    import logging

    from competition.ws_ab import freeze_blocks

    logging.basicConfig(level=logging.INFO)
    blocks = freeze_blocks("openai/gpt-oss-20b", n, seed)
    kinds = {}
    for b in blocks:
        kind = "mxfp4" if "_blocks" in b["layer"] else "dense"
        kinds[kind] = kinds.get(kind, 0) + 1
    return {
        "n": len(blocks),
        "kinds": kinds,
        "sample_layer": blocks[0]["layer"],
        "chunk_len": len(blocks[0]["chunk"]),
        "chunk_head": blocks[0]["chunk"][:4],
    }


if __name__ == "__main__":
    import sys

    print(probe.remote(int(sys.argv[1]) if len(sys.argv) > 1 else 8))
