"""The competition model card must render fully and carry the compliance fields."""

import yaml

from competition.model_card import render_kernel_vcv_card


def test_card_renders_all_fields():
    card = render_kernel_vcv_card(
        seed=731, alpha="0.5", steps=120, gens=4, batch=4, holdout=8,
        commit="abc123", job_id="job-1", base_pass_at_1="0.500", arm_pass_at_1="0.700",
    )
    assert "{" not in card, "unrendered template field"
    for needle in (
        "White Circle Halo Competition",
        "base_model: Qwen/Qwen3-4B-Instruct-2507",
        "license: apache-2.0",
        "seed 731",
        "alpha 0.5",
        "abc123",
        "job-1",
        "0.500",
        "0.700",
        "eval_kernel_api",
        "procedurally generated",
        "builds_on",
    ):
        assert needle in card, needle


def test_card_frontmatter_is_valid_yaml():
    card = render_kernel_vcv_card(
        seed=732, alpha="0", steps=120, gens=4, batch=4, holdout=8,
        commit="def456", job_id="job-2",
    )
    frontmatter = card.split("---")[1]
    meta = yaml.safe_load(frontmatter)
    assert meta["base_model"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert meta["license"] == "apache-2.0"
    assert "halo-competition" in meta["tags"]
