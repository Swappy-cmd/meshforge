"""Builds providers from config. The application imports only this module."""
from __future__ import annotations

from typing import Optional

from backend.core.config import CONFIG
from .base import PlannerProvider, VisionProvider, ProviderInfo
from .ollama_provider import OllamaPlanner, OllamaVision
from .openai_provider import OpenAICompatPlanner


class ProviderUnavailable(RuntimeError):
    pass


def get_planner() -> Optional[PlannerProvider]:
    cfg = CONFIG["planner"]
    host = cfg.get("host", "http://127.0.0.1:11434")
    if not CONFIG.external_allowed(host):
        return None
    kind = cfg.get("provider", "ollama")
    if kind == "ollama":
        return OllamaPlanner(cfg["model"], host, think=cfg.get("think", False))
    if kind in ("openai", "openai_compat"):
        return OpenAICompatPlanner(cfg["model"], cfg.get("base_url", host),
                                   cfg.get("api_key", "not-needed"))
    if kind == "none":
        return None
    raise ProviderUnavailable(f"unknown planner provider '{kind}'")


def get_vision() -> Optional[VisionProvider]:
    cfg = CONFIG["vision"]
    host = cfg.get("host", "http://127.0.0.1:11434")
    if not CONFIG.external_allowed(host):
        return None
    if cfg.get("provider", "ollama") == "ollama":
        return OllamaVision(cfg["model"], host)
    return None


def provider_status() -> list[dict]:
    out = []
    for fn in (get_planner, get_vision):
        try:
            p = fn()
            info = p.info() if p else ProviderInfo("none", fn.__name__, None,
                                                   False, "disabled by config")
        except Exception as e:
            info = ProviderInfo("error", fn.__name__, None, False, str(e))
        out.append(info.__dict__)
    return out
