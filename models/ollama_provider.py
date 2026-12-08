"""Ollama-backed providers. Uses Ollama's structured-output `format` field so
the planner returns schema-valid JSON rather than prose we have to scrape."""
from __future__ import annotations

import base64
import json
from typing import Optional

import httpx

from .base import PlannerProvider, VisionProvider, ProviderInfo

DEFAULT_HOST = "http://127.0.0.1:11434"


def _tags(host: str, timeout: float = 2.0) -> Optional[list[str]]:
    try:
        r = httpx.get(f"{host}/api/tags", timeout=timeout)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return None


class OllamaPlanner(PlannerProvider):
    def __init__(self, model: str, host: str = DEFAULT_HOST,
                 options: Optional[dict] = None, think: bool = False):
        self.model = model
        self.host = host.rstrip("/")
        self.options = options or {}
        # Planning is a short structured-extraction task; chain-of-thought adds
        # tens of seconds for no measured accuracy gain here.
        self.think = think

    def info(self) -> ProviderInfo:
        tags = _tags(self.host)
        if tags is None:
            return ProviderInfo("ollama", "planner", self.model, False,
                                f"Ollama not reachable at {self.host}")
        ok = self.model in tags
        return ProviderInfo(
            "ollama", "planner", self.model, ok,
            "ready" if ok else f"model '{self.model}' not pulled "
                               f"(have: {', '.join(tags[:6])})")

    def complete_json(self, system: str, user: str, schema: dict,
                      timeout: float = 120.0) -> dict:
        payload = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "think": self.think,
            "options": {"temperature": 0.1, **self.options},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=timeout)
        r.raise_for_status()
        content = r.json()["message"]["content"]
        return json.loads(content)


class OllamaVision(VisionProvider):
    def __init__(self, model: str, host: str = DEFAULT_HOST):
        self.model = model
        self.host = host.rstrip("/")

    def info(self) -> ProviderInfo:
        tags = _tags(self.host)
        if tags is None:
            return ProviderInfo("ollama", "vision", self.model, False,
                                f"Ollama not reachable at {self.host}")
        ok = self.model in tags
        return ProviderInfo("ollama", "vision", self.model, ok,
                            "ready" if ok else f"model '{self.model}' not pulled")

    def describe_image(self, image_path: str, prompt: str,
                       timeout: float = 120.0) -> str:
        with open(image_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode()
        payload = {
            "model": self.model, "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "user", "content": prompt, "images": [b64]}],
        }
        r = httpx.post(f"{self.host}/api/chat", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()["message"]["content"]
