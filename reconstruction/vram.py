"""VRAM lifecycle for generation.

Nova's stack (chat + vision + router + whisper/kokoro) is sized to fill the
RTX 5090 with a few GB of headroom. Hunyuan3D-2mv peaks at ~6 GB. Measured on
20 Sep 2026: with Nova's three Ollama models resident (27.2 GB) generation
dies with CUDA OOM at 31.6 GB.

This module makes room the same way Nova's own idle-unload does - by asking
Ollama to release a model (`keep_alive: 0`) - and restores it afterwards. It
changes NO configuration anywhere; an evicted model reloads on next use in a
few seconds. Everything it does is recorded and returned to the caller.
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx


@dataclass
class VramPlan:
    required_mb: int
    free_before_mb: int
    evicted: list[dict] = field(default_factory=list)
    free_after_mb: int = 0
    restored: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def sufficient(self) -> bool:
        return self.free_after_mb >= self.required_mb


def free_vram_mb() -> int:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return -1


def ollama_loaded(host: str) -> list[dict]:
    try:
        r = httpx.get(f"{host}/api/ps", timeout=3.0)
        r.raise_for_status()
        return [{"name": m["name"], "size_mb": int(m.get("size_vram", m.get("size", 0)) / 1e6)}
                for m in r.json().get("models", [])]
    except Exception:
        return []


def _evict(host: str, name: str) -> bool:
    try:
        httpx.post(f"{host}/api/generate", json={"model": name, "keep_alive": 0},
                   timeout=20.0)
        return True
    except Exception:
        return False


def _load(host: str, name: str) -> bool:
    try:
        httpx.post(f"{host}/api/generate",
                   json={"model": name, "keep_alive": "20m"}, timeout=180.0)
        return True
    except Exception:
        return False


def make_room(required_mb: int, host: str = "http://127.0.0.1:11434",
              margin_mb: int = 512) -> VramPlan:
    """Evict the SMALLEST resident Ollama models first until `required_mb`
    (+margin) is free. Smallest-first keeps the expensive-to-reload chat model
    resident whenever a cheap router/vision eviction is enough."""
    plan = VramPlan(required_mb=required_mb, free_before_mb=free_vram_mb())
    need = required_mb + margin_mb
    if plan.free_before_mb < 0:
        plan.notes.append("nvidia-smi unavailable; no VRAM guard applied")
        plan.free_after_mb = plan.free_before_mb
        return plan
    if plan.free_before_mb >= need:
        plan.free_after_mb = plan.free_before_mb
        return plan
    loaded = sorted(ollama_loaded(host), key=lambda m: m["size_mb"])
    if not loaded:
        plan.notes.append(f"only {plan.free_before_mb} MB free and no Ollama "
                          "models to evict; generation may OOM")
        plan.free_after_mb = plan.free_before_mb
        return plan
    for m in loaded:
        if free_vram_mb() >= need:
            break
        if _evict(host, m["name"]):
            plan.evicted.append(m)
            # Ollama frees asynchronously; poll briefly
            for _ in range(20):
                time.sleep(0.5)
                if free_vram_mb() >= need:
                    break
    plan.free_after_mb = free_vram_mb()
    if plan.evicted:
        plan.notes.append(
            "Temporarily released from VRAM for generation: "
            + ", ".join(f"{m['name']} ({m['size_mb']} MB)" for m in plan.evicted)
            + ". They reload on next use; nothing was reconfigured.")
    if not plan.sufficient:
        plan.notes.append(f"still only {plan.free_after_mb} MB free after "
                          f"evicting; generation may OOM")
    return plan


def restore(plan: VramPlan, host: str = "http://127.0.0.1:11434") -> VramPlan:
    """Warm evicted models back so the next Nova turn is not a cold load."""
    for m in plan.evicted:
        if _load(host, m["name"]):
            plan.restored.append(m["name"])
    if plan.restored:
        plan.notes.append("Restored to VRAM after generation: " + ", ".join(plan.restored))
    return plan
