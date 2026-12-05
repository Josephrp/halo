"""DPO pairing: failures are kept as rejected, verified rows as chosen, per prompt."""

import json

from competition.teacher_dpo import build_dpo_rows


def _row(prompt, completion, all_pass):
    return {
        "prompt": prompt, "completion": completion,
        "full_verdict": {"all_pass": all_pass}, "case": "c", "family": "f",
        "source": completion, "full_seconds": 1.0, "proxy_seconds": 1.0,
        "proxy_verdict": {"all_pass": all_pass}, "seed": 1, "provider": "t", "request_id": "x",
    }


GOOD = "```python\ndef custom_kernel(data):\n    return data * 2\n```"
BAD = "```python\ndef custom_kernel(data):\n    return data * 3\n```"
NOCODE = "I cannot do that"


def test_failures_become_rejected_not_dropped():
    rows = [_row("p1", GOOD, True), _row("p1", BAD, False), _row("p2", BAD, False), _row("p3", NOCODE, False)]
    dpo = build_dpo_rows(rows)
    # p1: one pair (good chosen, bad rejected); p2: no verified counterpart -> skipped;
    # p3: no kernel in completion -> skipped
    assert len(dpo) == 1
    assert dpo[0]["prompt"] == "p1"
    assert dpo[0]["chosen"] == GOOD and dpo[0]["rejected"] == BAD


def test_multiple_rejected_pair_with_same_chosen():
    rows = [_row("p1", GOOD, True), _row("p1", BAD, False), _row("p1", "```python\ndef custom_kernel(data):\n    return data\n```", False)]
    dpo = build_dpo_rows(rows)
    assert len(dpo) == 2
    assert all(r["chosen"] == GOOD for r in dpo)
    assert len({json.dumps(r, sort_keys=True) for r in dpo}) == 2
