"""OpenAI-compatible inference providers for competition work (partner best-use tracks).

Presets for the sponsors' token factories. Keys come from env vars, never from the repo:

- ``openrouter``: OPENROUTER_API_KEY, base https://openrouter.ai/api/v1
- ``nebius``:     NEBIUS_API_KEY,    base https://api.tokenfactory.nebius.com/v1

Every call returns the text plus the provider's request id and token usage, so traces can
prove what ran on which partner platform and how much (manifest section 6 / writeup
"Platforms used").
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass

PROVIDERS = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
    },
    "nebius": {
        "base_url": "https://api.tokenfactory.nebius.com/v1",
        "key_env": "NEBIUS_API_KEY",
    },
}


@dataclass
class ApiResult:
    text: str
    request_id: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int


def chat(provider: str, model: str, messages: list[dict], max_tokens: int = 1024,
         temperature: float = 0.0, timeout: float = 120.0) -> ApiResult:
    """One chat-completion call; raises ValueError on missing key/config, HTTPError on API errors."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {sorted(PROVIDERS)}")
    cfg = PROVIDERS[provider]
    key = os.environ.get(cfg["key_env"])
    if not key:
        raise ValueError(f"set {cfg['key_env']} to use the {provider} provider")
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }).encode()
    req = urllib.request.Request(
        cfg["base_url"] + "/chat/completions",
        data=body,
        headers={"authorization": f"Bearer {key}", "content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())
    message = payload["choices"][0]["message"]
    # reasoning-only routes return content=None with the text in `reasoning`
    choice = message.get("content") or message.get("reasoning") or ""
    usage = payload.get("usage", {})
    return ApiResult(
        text=choice,
        request_id=str(payload.get("id", "")),
        provider=provider,
        model=model,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
    )
