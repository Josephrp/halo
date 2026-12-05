"""Generate fully compliant HuggingFace model/dataset cards (README.md) for our uploads.

Follows the Hub model-card metadata spec (YAML front matter: license, base_model,
library_name, tags, pipeline_tag) plus the White Circle Halo Competition requirements:
the card states it is for the competition, the base model and its license, the exact
training/eval configuration (seed/alpha/steps), the eval command, data provenance and
builds_on.

Usage:
  python -m competition.model_card --repo Tonic/halo-kernel-vcv-best --kind model \
      --base-model Qwen/Qwen3-4B-Instruct-2507 --license apache-2.0 \
      --purpose "Kernel-VCV RL arm (seed 732, 30 steps, alpha=0)" \
      --eval-command "python -m competition.eval_kernel --base_url <server>/v1 --seed 732" \
      --data "competition/data/kernels (seeded, holdout families held out)" \
      --builds-on "" --push
"""

from __future__ import annotations

import argparse
import logging
import os

from huggingface_hub import HfApi

CARD_TEMPLATE = """---
library_name: {library_name}
license: {license}
base_model: {base_model}
pipeline_tag: {pipeline_tag}
tags:
- halo-competition
- whitecircle-halo-competition
{extra_tags}
---

# {title}

**For the White Circle Halo Competition.** Team lead: @MagellaX.

## What this is
{purpose}

## Base model
`{base_model}` (license: {license}). No weights are copied from any other submission;
this checkpoint is a LoRA/adapter or full fine-tune produced by Halo
(https://github.com/whitecircle/halo) inside the competition.

## Exact configuration
{config}

## Evaluation
Command:
```
{eval_command}
```
{results}

## Data provenance
{data}

## Reuse
builds_on: {builds_on}

## Limitations
{limitations}
"""


def render_card(
    *,
    title: str,
    purpose: str,
    base_model: str,
    license: str,
    pipeline_tag: str,
    library_name: str,
    config: str,
    eval_command: str,
    results: str,
    data: str,
    builds_on: str,
    limitations: str,
    extra_tags: str = "",
) -> str:
    return CARD_TEMPLATE.format(
        title=title, purpose=purpose, base_model=base_model, license=license,
        pipeline_tag=pipeline_tag, library_name=library_name, extra_tags=extra_tags,
        config=config, eval_command=eval_command, results=results, data=data,
        builds_on=builds_on or "[]", limitations=limitations,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--kind", default="model", choices=["model", "dataset"])
    ap.add_argument("--title", default="")
    ap.add_argument("--base-model", default="")
    ap.add_argument("--license", default="apache-2.0")
    ap.add_argument("--purpose", required=True)
    ap.add_argument("--config", default="")
    ap.add_argument("--eval-command", default="")
    ap.add_argument("--results", default="")
    ap.add_argument("--data", default="")
    ap.add_argument("--builds-on", default="")
    ap.add_argument("--limitations", default="")
    ap.add_argument("--out", default="README.md")
    ap.add_argument("--push", action="store_true")
    args = ap.parse_args()

    card = render_card(
        title=args.title or args.repo,
        purpose=args.purpose,
        base_model=args.base_model or "n/a (dataset)" if args.kind == "dataset" else args.base_model,
        license=args.license,
        pipeline_tag="text-generation" if args.kind == "model" else "text",
        library_name="transformers" if args.kind == "model" else "datasets",
        config=args.config, eval_command=args.eval_command, results=args.results,
        data=args.data, builds_on=args.builds_on, limitations=args.limitations,
    )
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(card)
    logging.info("wrote %s", args.out)
    if args.push:
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.upload_file(path_or_fileobj=args.out, path_in_repo="README.md",
                        repo_id=args.repo, repo_type=args.kind,
                        commit_message="docs: compliant model card (HF metadata + Halo Competition fields)")
        logging.info("pushed card to %s", args.repo)


if __name__ == "__main__":
    main()
