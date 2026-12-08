"""OpenAI-compatible local server (llama.cpp --server, vLLM, LM Studio, ...).

Off by default. Only used when configs/ names it explicitly - MeshForge never
sends data anywhere the user has not configured.
"""
from __future__ import annotations

import json
from typing import Optional

import httpx

from .base import PlannerProvider, VisionProvider, ProviderInfo


class OpenAICompatPlanner(PlannerProvider):
    def __init__(self, model: str, base_url: str, api_key: str = "not-needed"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def info(self) -> ProviderInfo:
        try:
            r = httpx.get(f"{self.base_url}/models",
                          headers={"Authorization": f"Bearer {self.api_key}"},
                          timeout=2.0)
            r.raise_for_status()
            return ProviderInfo("openai_compat", "planner", self.model, True, "ready")
        except Exception as e:
            return ProviderInfo("openai_compat", "planner", self.model, False,
                                f"unreachable: {type(e).__name__}")

    def complete_json(self, system: str, user: str, schema: dict,
                      timeout: float = 120.0) -> dict:
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "edit_plan", "schema": schema,
                                "strict": True},
            },
        }
        r = httpx.post(f"{self.base_url}/chat/completions", json=payload,
                       headers={"Authorization": f"Bearer {self.api_key}"},
                       timeout=timeout)
        r.raise_for_status()
        return json.loads(r.json()["choices"][0]["message"]["content"])
